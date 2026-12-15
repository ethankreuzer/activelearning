"""Acquisition-guided S3-GFN sampler for molecular active learning.

The sampler trains a fresh GP-MoLFormer policy from a pretrained checkpoint
for each active-learning round. It canonicalizes generated SMILES, scores them
with the active-learning acquisition function, trains with Relative Trajectory
Balance (RTB), and returns unique connected molecules with an explicitly
sampled fidelity.

Canonicalization parses each generated string with RDKit, rejects invalid or
disconnected molecules, and rewrites each valid molecule as RDKit's
deterministic canonical SMILES representation. This gives equivalent SMILES a
single representation for deduplication and downstream scoring.
"""

from __future__ import annotations

import copy
import logging
import math
import random
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Sequence

import torch
from torch import Tensor

from activelearning.acquisition.acquisition import log_of_scores
from activelearning.acquisition.cost_utility import cost_weighting_from_cost_fn
from activelearning.sampler.reward_calibration import (
    RewardCalibrationSettings,
    RewardScale,
    derive_reward_scale,
    load_prior_smiles,
)
from activelearning.sampler.reward_transform import (
    RewardTransform,
    apply_reward_transform,
)
from activelearning.sampler.sampler import Sampler
from activelearning.sampler.s3gfn._optional import (
    require_linear_schedule_with_warmup,
    require_rdkit,
)
from activelearning.sampler.s3gfn.logging import (
    S3GFNLoggingMixin,
    _RoundMetrics,
    write_generation_summary,
    write_pool_log,
    write_prior_score_log,
    write_reject_log,
    write_training_samples_log,
    write_training_steps_log,
)
from activelearning.sampler.s3gfn.model import S3GFNModel, TrajectoryLoss
from activelearning.sampler.s3gfn.replay_buffer import ReplayBuffer
from activelearning.sampler.s3gfn.resolved_settings import describe_lifecycle
from activelearning.sampler.s3gfn.synthesizability import SAScoreSynthesizability
from activelearning.utils.types import Candidate, Observation

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PreparedMoleculeBatch:
    """RDKit-canonicalized molecules and their acquisition-derived rewards.

    Canonicalization parses each string, rejects invalid or disconnected
    molecules, and rewrites valid molecules into one deterministic SMILES
    representation.

    Attributes
    ----------
    smiles : tuple[str, ...]
        Canonical connected SMILES strings retained from one generated batch.
    input_ids : Tensor
        Padded token ids for ``smiles`` on the model device.
    reward_scores : Tensor
        Transformed acquisition scores associated with ``smiles`` in float32.
        The loss multiplies these by ``beta`` to obtain ``log R``.
    acq_scores : tuple[float, ...]
        The untransformed acquisition values (``acq``) aligned with ``smiles``,
        kept for diagnostics only. Unlike ``reward_scores`` these do not change
        meaning with the reward transform, so they are comparable across arms.
    fidelity_indices : Tensor or None
        Optional terminal fidelity-action indices aligned with ``smiles``.
    synthesizable : tuple[bool, ...]
        Synthetic accessibility score (SA-score) threshold results aligned with ``smiles``.
    invalid_input_ids : Tensor or None
        The policy's OWN generated token ids for the rows canonicalization
        rejected, so they are absent from every other field here. These are the
        trajectories the policy actually sampled, not a re-encoding of the
        unparseable string: ``encode_smiles`` neither canonicalizes nor
        validates, so re-encoding would score a different trajectory than the
        one that was taken. They carry no SMILES, no acquisition score and no
        reward, because an unparseable molecule cannot be scored -- which is
        why they can only ever be used where reward scores are not needed.
        ``None`` when nothing was rejected.
    invalid_smiles : tuple[str, ...]
        The raw generated strings for those same rejected rows, in the same
        order. They are unparseable by construction, so they are stored only as
        identity: ``ReplayBuffer`` deduplicates on the string, and the FIFO
        policy the negative buffer uses never calls RDKit on it, unlike the
        reward policy.

        With ``desalt_largest_fragment`` on, these two fields ALSO hold the rows
        that were desalted: the policy's own token ids and raw string for a
        sample that carried a counter-ion tail. Those rows are present twice on
        purpose -- the stripped parent is a scored positive in the fields above,
        and the salted trajectory is a negative here -- so the contrastive term
        sees the same molecule with and without the tail and the only
        difference between the two is the tail.
    desalted_count : int
        How many rows of ``smiles`` were reduced to their largest fragment.
        Zero when desalting is off.
    log_scores : tuple[float, ...]
        The unclipped log acquisition aligned with ``smiles``, for diagnostics
        only: log GIBBON where the acquisition is GIBBON.
    """

    smiles: tuple[str, ...]
    input_ids: Tensor
    reward_scores: Tensor
    acq_scores: tuple[float, ...]
    synthesizable: tuple[bool, ...]
    fidelity_indices: Tensor | None = None
    invalid_input_ids: Tensor | None = None
    invalid_smiles: tuple[str, ...] = ()
    desalted_count: int = 0
    log_scores: tuple[float, ...] = ()


# Warn above this beta when the acquisition reports log-scale scores.
_LOG_SCORE_BETA_WARNING = 10.0

# Training steps between rewrites of the per-step log, so a job killed during
# training loses at most this many steps of it.
_STEP_LOG_INTERVAL = 100

# How the two replay minibatches are drawn: positives in proportion to reward,
# with replacement; negatives uniformly, without.
_POSITIVE_REPLAY_SAMPLING = {"reward_prioritized": True, "replace": True}
_NEGATIVE_REPLAY_SAMPLING = {"reward_prioritized": False}

# The RDKit rewrite applied to every generated molecule. Dropping isomeric
# SMILES removes stereochemistry.
_CANONICAL_SMILES_OPTIONS = {"canonical": True, "isomericSmiles": False}


class S3GFNSampler(S3GFNLoggingMixin, Sampler):
    """Generate canonical SMILES with an acquisition-guided S3-GFN policy.

    Generated strings are canonicalized by RDKit before scoring: invalid or
    disconnected molecules are discarded, and valid molecules are rewritten
    into one deterministic canonical SMILES representation.

    Each :meth:`sample` call creates a fresh trainable policy from the
    pretrained GP-MoLFormer checkpoint. The policy is optimized with RTB using
    acquisition-derived reward scores. A reward-prioritized replay buffer keeps
    synthesizable, chemically diverse trajectories, while an optional FIFO
    buffer supplies negative trajectories to the auxiliary contrastive loss.

    The sampler models molecules and, when multiple fidelities are configured,
    adds one categorical fidelity action after each terminal molecule. This
    fidelity action is an extension specific to this framework; it is not part
    of the upstream S3-GFN implementation.
    The frozen prior, tokenizer, and pretrained policy weights are cached
    across rounds; learned policy weights are not carried between rounds.
    """

    def __init__(
        self,
        n_samples: int,
        fidelities: Sequence[int],
        model_name_or_path: str = "ibm-research/GP-MoLFormer-Uniq",
        tokenizer_name_or_path: str = "ibm-research/MoLFormer-XL-both-10pct",
        *,
        trust_remote_code: bool = True,
        deterministic_eval: bool | None = True,
        compile_strategy: Literal[
            "none", "training_only", "training_and_generation"
        ] = "none",
        torch_compile_mode: str = "default",
        torch_compile_dynamic: bool | None = True,
        attention_mask_adapter: bool = False,
        compile_prior_scorer: bool = False,
        model_dtype: Literal["float32", "bfloat16"] = "float32",
        cache_dir: str | None = None,
        max_length: int = 140,
        batch_size: int = 64,
        replay_batch_size: int = 64,
        generation_batch_size: int | None = None,
        n_train_steps: int = 5000,
        num_warmup_steps: int = 100,
        learning_rate: float = 1.0e-4,
        log_z_learning_rate: float = 1.0e-3,
        initial_log_z: float = 0.0,
        loss: TrajectoryLoss = "rtb",
        beta: float = 50.0,
        reward_transform: RewardTransform = "exponential",
        log_score_floor: float | None = None,
        reward_calibration: RewardCalibrationSettings | None = None,
        aux_coefficient: float = 1.0e-4,
        buffer_size: int = 6400,
        sa_threshold: float = 4.0,
        sampling_temperature: float = 1.0,
        gradient_clip_norm: float = 10.0,
        max_generation_attempts: int | None = None,
        min_pool_size: int | None = None,
        desalt_largest_fragment: bool = False,
        block_fragment_separator: bool = False,
        reject_sample_size: int = 2000,
        reject_log_path: str | None = None,
        pool_log_path: str | None = None,
        training_sample_log_path: str | None = None,
        training_step_log_path: str | None = None,
        prior_score_log_path: str | None = None,
        generation_summary_path: str | None = None,
        step_bin_size: int = 100,
        seed: int = 42,
    ) -> None:
        """Initialize an acquisition-guided S3-GFN sampler.

        Parameters
        ----------
        n_samples : int
            Number of unique candidates returned by each :meth:`sample` call.
        fidelities : Sequence[int]
            Fidelity levels available to the terminal action. One level keeps
            the molecule-only trajectory; multiple levels add one final action.
        model_name_or_path : str, optional
            Hugging Face identifier or local path for the pretrained
            GP-MoLFormer causal language model.
        tokenizer_name_or_path : str, optional
            Hugging Face identifier or local path for its tokenizer.
        trust_remote_code : bool, optional
            Whether Transformers may load custom model and tokenizer code.
            This defaults to ``True`` because the default GP-MoLFormer
            checkpoint requires custom code. Only enable it for trusted model
            repositories.
        deterministic_eval : bool, optional
            Whether to pass the GP-MoLFormer-specific ``deterministic_eval``
            option to Transformers. It defaults to ``True`` so the frozen
            prior returns a stable likelihood for the same molecule; the
            checkpoint's own config would otherwise redraw the linear-attention
            random features on every forward pass. Set this to ``None`` for
            checkpoints that do not support it.
        compile_strategy : {"none", "training_only", "training_and_generation"}, optional
            Compilation behavior. ``"none"`` is eager, ``"training_only"``
            compiles differentiable policy likelihoods, and
            ``"training_and_generation"`` also compiles final generation.
        torch_compile_mode : str, optional
            TorchInductor mode passed to :func:`torch.compile` when compiled
            generation is enabled.
        torch_compile_dynamic : bool or None, optional
            Dynamic-shape policy passed to :func:`torch.compile`.
        attention_mask_adapter : bool, optional
            Enable the pinned GP-MoLFormer attention-mask compile adapter.
        compile_prior_scorer : bool, optional
            Compile frozen-prior sequence scoring as a separate no-grad graph.
        model_dtype : {"float32", "bfloat16"}, optional
            Floating-point dtype for the S3-GFN policy, prior, fidelity head,
            and loss tensors.
        cache_dir : str or None, optional
            Directory used for Hugging Face downloads and cache files.
        max_length : int, optional
            Maximum generated sequence length, including special tokens.
            Tokenization retains full EOS-terminated sequences for RTB.
        batch_size : int, optional
            Number of molecules generated for each training step.
        replay_batch_size : int, optional
            Maximum number of positive and negative trajectories sampled for a
            replay update.
        generation_batch_size : int or None, optional
            Number of molecules generated for each final generation attempt.
            ``None`` inherits ``batch_size``.
        n_train_steps : int, optional
            Number of policy-training iterations per active-learning round.
            Zero samples directly from a fresh pretrained policy.
        num_warmup_steps : int, optional
            Number of linear learning-rate warmup steps. Zero disables the
            Transformers scheduler.
        learning_rate : float, optional
            AdamW learning rate for policy parameters.
        log_z_learning_rate : float, optional
            AdamW learning rate for the trainable RTB normalizer ``log Z``. It
            is one scalar and carries no weight decay.
        initial_log_z : float, optional
            Starting value of ``log Z`` in each round. The true value is
            ``log E[R]`` under the pretrained prior; starting far from it opens
            training with a uniform residual that the policy, not the scalar,
            ends up absorbing. Unused under ``loss="vargrad"``.
        loss : {"rtb", "vargrad"}, optional
            Trajectory objective. ``"rtb"`` learns ``log_z`` as a parameter and
            is sensitive to where ``initial_log_z`` starts. ``"vargrad"``
            substitutes the batch's own optimal normalizer, leaving the
            variance of the residual: no scalar to place, to tune a learning
            rate for, or to starve of updates when few molecules survive. Its
            gradient is purely within-batch, so a one-molecule batch carries no
            signal and a near-constant reward carries little.
        beta : float, optional
            Reward inverse temperature used to convert acquisition scores into
            RTB log rewards.
        reward_transform : {"exponential", "power"}, optional
            Shape of the reward built from the acquisition score; see
            :mod:`activelearning.sampler.reward_transform`. ``beta`` is that
            transform's parameter, so its usable range differs between the two.
        log_score_floor : float or None, optional
            Fixed lower bound, in nats, on the logged score under the ``power``
            transform, so a molecule's reward does not depend on its batch.
            ``None`` floors each batch against its own maximum. Ignored by
            ``exponential``.
        reward_calibration : RewardCalibrationSettings or None, optional
            When given, ``beta`` and ``log_score_floor`` are not fixed: every
            round, after the acquisition is updated and before the policy
            trains, the fixed prior sample is rescored and both are re-derived
            from it for the constant K (see
            :mod:`activelearning.sampler.reward_calibration`). The ``beta`` and
            ``log_score_floor`` passed in are then only placeholders until the
            first round overwrites them. Requires the ``power`` transform and a
            single fidelity.
        aux_coefficient : float, optional
            Weight of the negative replay contrastive loss. Zero disables the
            negative replay buffer and auxiliary loss.
        buffer_size : int, optional
            Capacity of each replay buffer.
        sa_threshold : float, optional
            Maximum synthetic accessibility score accepted as synthesizable.
        sampling_temperature : float, optional
            Temperature used when sampling policy tokens.
        gradient_clip_norm : float, optional
            Maximum global norm for all optimized policy, fidelity-head, and
            ``log Z`` gradients.
        reject_sample_size : int, optional
            Rejected generations retained per round as a reservoir sample, for
            inspecting *why* validity is being lost. Counts are always exact
            and unaffected by this; zero keeps counts only.
        reject_log_path : str or None, optional
            CSV written at the end of each round's sampling with the retained
            rejects. ``{round}`` in the path is replaced by the round index.
            None disables the file, leaving the counts in the metrics.
        prior_score_log_path : str or None, optional
            Gzipped CSV of every prior molecule's unclipped log acquisition,
            written when ``reward_calibration`` scores the prior and before
            training starts: the distribution that round's ``beta`` and floor
            were derived from. ``{round}`` is replaced by the round index. None
            disables it.
        pool_log_path : str or None, optional
            CSV of the generated candidate pool, written as soon as generation
            finishes. ``{round}`` is replaced by the round index. The run
            writer's ``scored_samples.csv`` holds the same molecules but only
            once the round *completes*, so a round that later times out in the
            oracle loses a pool that cost hours to generate. This file is the
            copy that survives, and the input for scoring the pool against the
            prior's molecules afterwards. None disables it.
        step_bin_size : int, optional
            Training steps reduced to one median point on the per-step
            figures. At one point per step a 10,000-step round plots the
            batch-to-batch spread rather than the trend, and thinning the
            line keeps every surviving point as noisy as it was. The median
            rather than the mean, because one batch holding a rare
            high-information molecule should not move the level. 1 disables
            the binning.
        max_generation_attempts : int or None, optional
            Maximum number of final-generation samples attempted before
            failing. Defaults to
            ``max(n_samples * 20, generation_batch_size * 2)`` after applying
            the ``batch_size`` fallback.
        min_pool_size : int or None, optional
            Smallest pool a round may carry forward when final generation hits
            ``max_generation_attempts`` before collecting ``n_samples`` unique
            molecules. At or above it the round proceeds with the partial pool,
            logging a warning; below it the sampler raises as before. ``None``
            (default) is strict: anything short of ``n_samples`` raises. Must
            lie in ``[1, n_samples]``. Generation still stops the moment
            ``n_samples`` is reached, so this only ever matters at the cap.
        desalt_largest_fragment : bool, optional
            When a generated molecule has several fragments (a drug plus a
            counter-ion such as ``.Cl``), keep the fragment with the most heavy
            atoms and score that, instead of rejecting the whole sample. The
            policy is trained on the stripped SMILES, and the salted trajectory
            it actually sampled goes to the negative buffer so the contrastive
            loss can push the tail down. Off by default, which rejects every
            multi-fragment sample as before.
        block_fragment_separator : bool, optional
            Never sample a token containing ``"."``, and renormalize the policy
            and the prior without it in the loss. A counter-ion tail costs the
            policy almost nothing, because a stripped salt keeps its reward and
            an unfinished one never reaches a loss, so a policy free to write
            them gives tails to the molecules it should stop proposing. Off by
            default.
        seed : int, optional
            Base seed. The active-learning round index is added to it before
            seeding Python, PyTorch, and CUDA generators.

        Raises
        ------
        ValueError
            If a count, hyperparameter, fidelity list, or seed is invalid.
        """
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        if not fidelities:
            raise ValueError("fidelities must contain at least one level.")
        if len(set(fidelities)) != len(fidelities):
            raise ValueError("fidelities must not contain duplicates.")
        if max_length < 2:
            raise ValueError("max_length must be at least two.")
        if batch_size <= 0 or replay_batch_size <= 0:
            raise ValueError("batch_size and replay_batch_size must be positive.")
        if generation_batch_size is not None and generation_batch_size <= 0:
            raise ValueError("generation_batch_size must be positive when provided.")
        if n_train_steps < 0:
            raise ValueError("n_train_steps must be nonnegative.")
        if num_warmup_steps < 0:
            raise ValueError("num_warmup_steps must be nonnegative.")
        if learning_rate <= 0.0 or log_z_learning_rate <= 0.0:
            raise ValueError("learning rates must be positive.")
        if not math.isfinite(initial_log_z):
            raise ValueError("initial_log_z must be finite.")
        if loss not in ("rtb", "vargrad"):
            raise ValueError("loss must be 'rtb' or 'vargrad'.")
        if beta <= 0.0 or not math.isfinite(beta):
            raise ValueError("beta must be a finite positive value.")
        if log_score_floor is not None and not math.isfinite(log_score_floor):
            raise ValueError("log_score_floor must be finite when provided.")
        if reward_calibration is not None:
            if reward_transform != "power":
                raise ValueError(
                    "reward_calibration derives beta from log R = beta * log(score), "
                    "which is the 'power' transform; reward_transform is "
                    f"{reward_transform!r}."
                )
            if len(tuple(fidelities)) != 1:
                raise ValueError(
                    "reward_calibration scores the prior sample at one fidelity, "
                    f"but {len(tuple(fidelities))} were configured."
                )
        if aux_coefficient < 0.0 or not math.isfinite(aux_coefficient):
            raise ValueError("aux_coefficient must be finite and nonnegative.")
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive.")
        if sa_threshold < 0.0 or not math.isfinite(sa_threshold):
            raise ValueError("sa_threshold must be finite and nonnegative.")
        if sampling_temperature <= 0.0 or not math.isfinite(sampling_temperature):
            raise ValueError("sampling_temperature must be finite and positive.")
        if gradient_clip_norm <= 0.0 or not math.isfinite(gradient_clip_norm):
            raise ValueError("gradient_clip_norm must be finite and positive.")
        if max_generation_attempts is not None and max_generation_attempts <= 0:
            raise ValueError("max_generation_attempts must be positive.")
        if min_pool_size is not None and not (1 <= min_pool_size <= n_samples):
            raise ValueError(
                f"min_pool_size must be between 1 and n_samples ({n_samples}), "
                f"got {min_pool_size}."
            )
        if reject_sample_size < 0:
            raise ValueError("reject_sample_size must be nonnegative.")
        if step_bin_size < 1:
            raise ValueError("step_bin_size must be at least 1.")
        if seed < 0:
            raise ValueError("seed must be nonnegative.")
        if compile_strategy not in {
            "none",
            "training_only",
            "training_and_generation",
        }:
            raise ValueError(
                "compile_strategy must be one of 'none', 'training_only', "
                "or 'training_and_generation'."
            )
        if compile_strategy != "none" and not torch_compile_mode:
            raise ValueError(
                "torch_compile_mode must not be empty when compilation is enabled."
            )
        if model_dtype not in {"float32", "bfloat16"}:
            raise ValueError("model_dtype must be one of 'float32' or 'bfloat16'.")

        self.n_samples = n_samples
        self.fidelities = tuple(int(fidelity) for fidelity in fidelities)
        self.model_name_or_path = model_name_or_path
        self.tokenizer_name_or_path = tokenizer_name_or_path
        self.trust_remote_code = trust_remote_code
        self.deterministic_eval = deterministic_eval
        self.compile_strategy = compile_strategy
        self.torch_compile_mode = torch_compile_mode
        self.torch_compile_dynamic = torch_compile_dynamic
        self.attention_mask_adapter = attention_mask_adapter
        self.compile_prior_scorer = compile_prior_scorer
        self.model_dtype = model_dtype
        self.cache_dir = cache_dir
        self.max_length = max_length
        self.batch_size = batch_size
        self.replay_batch_size = replay_batch_size
        self.generation_batch_size = generation_batch_size
        self.n_train_steps = n_train_steps
        self.num_warmup_steps = num_warmup_steps
        self.learning_rate = learning_rate
        self.log_z_learning_rate = log_z_learning_rate
        self.initial_log_z = initial_log_z
        self.loss = loss
        self.beta = beta
        self.reward_transform = reward_transform
        self.log_score_floor = log_score_floor
        self.reward_calibration = reward_calibration
        self._prior_candidates: list[Candidate] | None = None
        self.aux_coefficient = aux_coefficient
        self.buffer_size = buffer_size
        self.sa_threshold = sa_threshold
        self.sampling_temperature = sampling_temperature
        self.gradient_clip_norm = gradient_clip_norm
        self.max_generation_attempts = (
            max_generation_attempts
            if max_generation_attempts is not None
            else max(n_samples * 20, self.effective_generation_batch_size * 2)
        )
        self.min_pool_size = min_pool_size
        self.desalt_largest_fragment = desalt_largest_fragment
        self.block_fragment_separator = block_fragment_separator
        self.reject_sample_size = reject_sample_size
        self.reject_log_path = reject_log_path
        self.pool_log_path = pool_log_path
        self.training_sample_log_path = training_sample_log_path
        self.training_step_log_path = training_step_log_path
        self.prior_score_log_path = prior_score_log_path
        self.generation_summary_path = generation_summary_path
        self.step_bin_size = step_bin_size
        self.seed = seed
        # Separate from the global seed so sampling rejects never consumes
        # draws the policy would otherwise have made.
        self._reject_rng = random.Random(seed)
        self._pretrained_model: S3GFNModel | None = None
        self._round_index = 0
        self._round_metrics = _RoundMetrics()
        self._resolved_settings: dict[str, Any] = {}
        # Global gradient norm of the latest update, before clipping; None when
        # no update has run since it was last cleared.
        self._last_gradient_norm: float | None = None

    @property
    def effective_model_dtype(self) -> torch.dtype:
        """Return the floating-point dtype used by S3-GFN model tensors."""
        if self.model_dtype == "float32":
            return torch.float32
        return torch.bfloat16

    @property
    def effective_generation_batch_size(self) -> int:
        """Return the final-generation batch size, including its fallback."""
        return (
            self.batch_size
            if self.generation_batch_size is None
            else self.generation_batch_size
        )

    def sample(
        self,
        acquisition: Any | None = None,
        observations: Iterable[Observation] | None = None,
        cost_fn: Callable[[Sequence[Candidate]], list[float]] | None = None,
    ) -> Sequence[Candidate]:
        """Optionally train a fresh policy and return unique candidates.

        Parameters
        ----------
        acquisition : Any, optional
            Singleton-scoring acquisition function used to turn generated
            molecule-fidelity pairs into RTB reward scores. Required when
            ``n_train_steps`` is positive and ignored when it is zero.
        observations : Iterable[Observation], optional
            Current active-learning observations. Accepted for the common
            sampler interface but intentionally unused: each round starts from
            the pretrained policy and does not warm-start from observations.
        cost_fn : callable, optional
            Function returning one positive cost per candidate. When provided,
            acquisition scores are inverse-cost weighted before becoming
            reward scores.

        Returns
        -------
        Sequence[Candidate]
            ``n_samples`` unique candidates with canonical connected SMILES and
            sampled fidelity levels; fewer, but at least ``min_pool_size``, only
            when generation hit the attempt cap and ``min_pool_size`` is set.

        Raises
        ------
        ValueError
            If training is enabled but no compatible acquisition is supplied.
        RuntimeError
            If bounded final-generation retries cannot produce enough unique
            valid molecules.
        """
        self._round_metrics = _RoundMetrics()
        _ = observations
        if self.n_train_steps:
            # Before the contract check: its beta warnings must read the beta
            # the round will train with, not the placeholder. A missing
            # acquisition falls through to the check, which raises.
            if self.reward_calibration is not None and acquisition is not None:
                self._calibrate_reward(acquisition, cost_fn)
            self._validate_acquisition(acquisition)

        self._set_round_seed()
        round_number = self._round_index + 1
        _logger.info(
            "S3-GFN round %d started: target=%d candidate(s), train_steps=%d, "
            "batch_size=%d, device=%s.",
            round_number,
            self.n_samples,
            self.n_train_steps,
            self.batch_size,
            self.device,
        )
        _logger.info("S3-GFN round %d: loading molecule dependencies.", round_number)
        molecule_chem, _, _ = require_rdkit()
        model = self._new_round_model()
        if not self.n_train_steps:
            self._report_settings(model=model)
        if self.n_train_steps:
            synthesizability = SAScoreSynthesizability(threshold=self.sa_threshold)
            positive_buffer, negative_buffer = self._create_replay_buffers(
                pad_token_id=model.pad_token_id
            )
            if self.compile_strategy != "none":
                model.compile_policy(
                    mode=self.torch_compile_mode,
                    dynamic=self.torch_compile_dynamic,
                    training_only=self.compile_strategy == "training_only",
                )
                if self.compile_prior_scorer:
                    model.compile_prior_scorer(
                        mode=self.torch_compile_mode,
                        dynamic=self.torch_compile_dynamic,
                    )
                _logger.info(
                    "S3-GFN round %d: torch.compile enabled with mode=%s; "
                    "the first training step includes lazy compilation.",
                    round_number,
                    self.torch_compile_mode,
                )

            training_started = time.perf_counter()
            self._train_round(
                model=model,
                synthesizability=synthesizability,
                positive_buffer=positive_buffer,
                negative_buffer=negative_buffer,
                molecule_chem=molecule_chem,
                acquisition=acquisition,
                cost_fn=cost_fn,
            )
            self.round_metrics.training_duration_s = (
                time.perf_counter() - training_started
            )
            self.round_metrics.positive_buffer_size = len(positive_buffer)
            self.round_metrics.negative_buffer_size = (
                len(negative_buffer) if negative_buffer is not None else 0
            )
            _logger.info("S3-GFN round %d: policy training complete.", round_number)
        else:
            self.round_metrics.training_duration_s = 0.0
            _logger.info(
                "S3-GFN round %d: skipping policy training; sampling from the "
                "fresh pretrained policy.",
                round_number,
            )

        generation_started = time.perf_counter()
        try:
            candidates = self._generate_final_candidates(
                model=model,
                molecule_chem=molecule_chem,
            )
        finally:
            # A round that cannot reach n_samples raises here, and that is
            # exactly the round whose rejects explain why. Write them first.
            self._write_reject_log(round_number)
            # The per-step series is the only record of a trained policy (it
            # is not checkpointed), so a policy too degenerate to yield
            # n_samples must not take its own training curves down with it.
            # After training and generation, so both hold the whole round.
            self._write_training_logs(round_number)
            # The counts that say WHY a round failed -- attempts, yield, reject
            # reasons -- exist nowhere else on disk: the round's metrics are
            # flushed only after generation succeeds, so round_history.jsonl is
            # empty for exactly the arms that collapsed.
            self._write_generation_summary(
                round_number,
                generation_elapsed_s=time.perf_counter() - generation_started,
            )
        self._write_pool_log(round_number, candidates)
        self.round_metrics.generation_duration_s = (
            time.perf_counter() - generation_started
        )
        _logger.info(
            "S3-GFN round %d complete: generated %d candidate(s).",
            round_number,
            len(candidates),
        )
        self._round_index += 1
        return candidates

    def get_resume_state(self) -> dict[str, Any]:
        """Return the round count, which seeds each round, and the latest reward scale."""
        return {
            "round_index": self._round_index,
            "beta": self.beta,
            "log_score_floor": self.log_score_floor,
            "initial_log_z": self.initial_log_z,
        }

    def set_resume_state(self, state: Mapping[str, Any]) -> None:
        """Restore what :meth:`get_resume_state` returned."""
        self._round_index = int(state["round_index"])
        self.beta = state["beta"]
        self.log_score_floor = state["log_score_floor"]
        # Absent from runs saved before log_z was calibrated.
        self.initial_log_z = state.get("initial_log_z", self.initial_log_z)

    def get_resolved_settings(self) -> dict[str, Any]:
        """Return what the latest policy was built and trained with.

        Returns
        -------
        dict[str, Any]
            See :func:`~activelearning.sampler.s3gfn.resolved_settings.describe_lifecycle`.
            Empty until :meth:`sample` has built a policy.
        """
        return self._resolved_settings

    def _report_settings(self, *, model: S3GFNModel, **objects: Any) -> None:
        """Describe this lifecycle's objects and tell the listener."""
        try:
            self._resolved_settings = describe_lifecycle(
                self,
                model=model,
                positive_sampling=_POSITIVE_REPLAY_SAMPLING,
                negative_sampling=_NEGATIVE_REPLAY_SAMPLING,
                canonical_smiles_options=_CANONICAL_SMILES_OPTIONS,
                **objects,
            )
        except Exception:
            # A record must never cost the round it describes.
            _logger.warning(
                "Could not read the S3-GFN's resolved settings, so they are "
                "missing from this run's record.",
                exc_info=True,
            )
            return
        if self.settings_listener is not None:
            self.settings_listener()

    def _new_round_model(self) -> S3GFNModel:
        """Create a fresh policy from cached pretrained model components."""
        if self._pretrained_model is None:
            _logger.info(
                "S3-GFN pretrained model cache is empty; loading policy and prior."
            )
            self._pretrained_model = S3GFNModel.from_pretrained(
                policy_model_name_or_path=self.model_name_or_path,
                tokenizer_name_or_path=self.tokenizer_name_or_path,
                trust_remote_code=self.trust_remote_code,
                deterministic_eval=self.deterministic_eval,
                cache_dir=self.cache_dir,
                device=self.device,
                dtype=self.effective_model_dtype,
                n_fidelities=len(self.fidelities),
            )
            self._keep_pretrained_template_on_cpu()
        else:
            _logger.info("Reusing cached S3-GFN pretrained model components.")
            # The prior is read on every training step, so it is deliberately kept
            # resident on the accelerator rather than cycled to CPU between rounds.
            self._keep_pretrained_template_on_cpu()

        policy = copy.deepcopy(self._pretrained_model.policy)
        model = S3GFNModel(
            policy=policy,
            prior=self._pretrained_model.prior,
            tokenizer=self._pretrained_model.tokenizer,
            initial_log_z=self.initial_log_z,
            fidelity_head=copy.deepcopy(self._pretrained_model.fidelity_head),
            loss=self.loss,
            block_fragment_separator=self.block_fragment_separator,
        ).to(self.device)
        if self.attention_mask_adapter:
            model.enable_attention_mask_adapter()
        model.policy.train()
        model.prior.eval()
        _logger.info("Fresh trainable S3-GFN policy initialized.")
        return model

    def _keep_pretrained_template_on_cpu(self) -> None:
        """Keep the cached policy template off accelerator memory."""
        if self._pretrained_model is None:
            return
        self._pretrained_model.policy.to("cpu")
        if self._pretrained_model.fidelity_head is not None:
            self._pretrained_model.fidelity_head.to("cpu")

    def _calibrate_reward(
        self,
        acquisition: Any,
        cost_fn: Callable[[Sequence[Candidate]], list[float]] | None,
    ) -> RewardScale:
        """Re-derive ``beta``, ``log_score_floor`` and RTB's starting ``log_z``.

        Rescores the fixed prior sample with the acquisition this round's policy
        will be trained against. That has to be the same updated object: GIBBON
        draws its posterior max-values when it is updated, so a separately
        updated copy would score the prior sample on a different scale from the
        reward it is calibrating.

        Raises
        ------
        ValueError
            From :func:`derive_reward_scale`, before any training has started.
        """
        settings = self.reward_calibration
        assert settings is not None
        if self._prior_candidates is None:
            fidelity = self.fidelities[0]
            self._prior_candidates = [
                Candidate(x=smiles, fidelity=fidelity)
                for smiles in load_prior_smiles(
                    settings.prior_set_path, settings.smiles_column
                )
            ]
            _logger.info(
                "Loaded %d prior molecule(s) from %s for reward calibration.",
                len(self._prior_candidates),
                settings.prior_set_path,
            )
        started = time.perf_counter()
        _, log_scores = _acquisition_values_and_logs(
            acquisition, self._prior_candidates, cost_fn=cost_fn
        )
        # Before the scale is derived, so a prior that cannot be calibrated on
        # still leaves the scores that show why.
        self._write_prior_score_log(
            self._round_index + 1,
            log_scores,
            column=getattr(acquisition, "log_score_column", "log_acquisition"),
        )
        # The acquisition's own log scores, NOT the logarithm of its values.
        # With log_space=true and log_output=false, GIBBON returns the
        # information gain on the value scale, where most of a prior sample
        # underflows to exactly 0, and supplies the log-space scores alongside
        # precisely so the calibration does not have to re-log the zeros. Taking
        # log_scores_from_values(values) here made over half the PLL prior -inf
        # at round 2 and killed the run; the scores themselves were finite.
        scale = derive_reward_scale(
            log_scores,
            settings.k,
            floor_percentile=settings.floor_percentile,
        )
        elapsed = time.perf_counter() - started
        previous = (self.beta, self.log_score_floor)
        self.beta = scale.beta
        self.log_score_floor = scale.floor
        # VarGrad solves for log_z in every batch, so it has no starting value.
        if self.loss == "rtb":
            self.initial_log_z = scale.log_z + settings.log_z_offset
        # Scoring 84k molecules through GIBBON holds tens of GiB; hand it back
        # before the policy is built.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.round_metrics.reward_calibration = {
            "k": scale.k,
            "beta": scale.beta,
            "log_score_floor": scale.floor,
            "median": scale.median,
            "p99": scale.p99,
            "spread": scale.spread,
            "log_z_estimate": scale.log_z,
            **({"initial_log_z": self.initial_log_z} if self.loss == "rtb" else {}),
            "n": scale.n,
            "seconds": elapsed,
        }
        _logger.info(
            "S3-GFN reward calibrated for K=%g on %d prior molecule(s): "
            "beta=%.6g, log_score_floor=%.4g (median=%.4g, p99=%.4g, spread=%.4g "
            "nats; was beta=%.6g, floor=%s); prior log_z=%.4g, %s; took %.1fs.",
            scale.k,
            scale.n,
            scale.beta,
            scale.floor,
            scale.median,
            scale.p99,
            scale.spread,
            previous[0],
            "unset" if previous[1] is None else f"{previous[1]:.4g}",
            scale.log_z,
            f"starting at {self.initial_log_z:.4g}"
            if self.loss == "rtb"
            else "unused by vargrad",
            elapsed,
        )
        return scale

    def _validate_acquisition(self, acquisition: Any | None) -> None:
        """Validate the singleton-scoring acquisition contract."""
        if acquisition is None:
            raise ValueError("S3GFNSampler requires an acquisition function.")
        if not getattr(acquisition, "supports_singleton_scoring", True):
            raise ValueError(
                f"{type(acquisition).__name__} does not support singleton scoring. "
                "S3GFNSampler requires an acquisition with score()."
            )
        log_scale_acquisition = getattr(acquisition, "score_scale", "value") == "log"
        if log_scale_acquisition and self.reward_transform == "power":
            raise ValueError(
                f"{type(acquisition).__name__} already returns log-scale scores, so "
                "the 'power' reward transform would take the logarithm twice. Use one "
                "or the other: the transform keeps score() on the value scale for the "
                "selector, which is usually what you want."
            )
        if self.reward_transform == "power" and self.beta > _LOG_SCORE_BETA_WARNING:
            warnings.warn(
                f"The 'power' reward transform reads beta as an exponent, so "
                f"beta={self.beta:g} makes R proportional to acquisition**{self.beta:g}. "
                "Such a large exponent concentrates the reward on very few molecules; "
                "beta below 1 is the usual range for this transform.",
                UserWarning,
                stacklevel=2,
            )
        if log_scale_acquisition and self.beta > _LOG_SCORE_BETA_WARNING:
            warnings.warn(
                f"{type(acquisition).__name__} returns log-scale scores, so the RTB "
                f"target log R = beta * score gives R proportional to "
                f"acquisition**beta with beta={self.beta:g}. Such a large exponent "
                "concentrates the reward on very few molecules; beta around 1 "
                "(R proportional to the acquisition) is recommended.",
                UserWarning,
                stacklevel=2,
            )

    def _create_replay_buffers(
        self,
        *,
        pad_token_id: int,
    ) -> tuple[ReplayBuffer, ReplayBuffer | None]:
        """Create the positive and optional negative replay buffers."""
        seed = self.seed + self._round_index
        positive_buffer = ReplayBuffer(
            pad_token_id=pad_token_id,
            capacity=self.buffer_size,
            policy="reward",
            seed=seed,
        )
        negative_buffer = (
            ReplayBuffer(
                pad_token_id=pad_token_id,
                capacity=self.buffer_size,
                policy="fifo",
                seed=seed,
            )
            if self.aux_coefficient > 0.0
            else None
        )
        return positive_buffer, negative_buffer

    def _build_training_optimizer(
        self,
        model: S3GFNModel,
    ) -> torch.optim.Optimizer:
        """Build the AdamW optimizer used by one policy-training lifecycle."""
        policy_parameters = list(model.policy.parameters())
        if model.fidelity_head is not None:
            policy_parameters.extend(model.fidelity_head.parameters())
        groups: list[dict[str, Any]] = [
            {"params": policy_parameters, "lr": self.learning_rate}
        ]
        if self.loss != "vargrad":
            # log_z estimates a normalizer, not a weight: AdamW's default
            # decay would pull it back toward zero, short of its true value.
            # VarGrad has no such parameter -- it takes the batch's own
            # optimum -- so handing log_z to the optimizer would let weight
            # decay and momentum drift a value nothing reads.
            groups.append(
                {
                    "params": [model.log_z],
                    "lr": self.log_z_learning_rate,
                    "weight_decay": 0.0,
                }
            )
        return torch.optim.AdamW(groups)

    def _train_round(
        self,
        *,
        model: S3GFNModel,
        synthesizability: SAScoreSynthesizability,
        positive_buffer: ReplayBuffer,
        negative_buffer: ReplayBuffer | None,
        molecule_chem: Any,
        acquisition: Any,
        cost_fn: Callable[[Sequence[Candidate]], list[float]] | None,
    ) -> None:
        """Run the configured training steps and advance the scheduler."""
        optimizer = self._build_training_optimizer(model)
        scheduler = self._build_scheduler(optimizer)
        # Everything training computes with exists now, hours before it ends.
        self._report_settings(
            model=model,
            optimizer=optimizer,
            positive_buffer=positive_buffer,
            negative_buffer=negative_buffer,
            synthesizability=synthesizability,
        )
        progress_interval = max(1, self.n_train_steps // 10)
        _logger.info(
            "S3-GFN policy training started: %d step(s), batch_size=%d.",
            self.n_train_steps,
            self.batch_size,
        )

        for step_index in range(self.n_train_steps):
            step_started = time.perf_counter()
            (
                generated_count,
                valid_count,
                synthesizable_count,
                online_loss,
                replay_loss,
                auxiliary_loss,
            ) = self._train_step(
                model=model,
                synthesizability=synthesizability,
                positive_buffer=positive_buffer,
                negative_buffer=negative_buffer,
                molecule_chem=molecule_chem,
                acquisition=acquisition,
                cost_fn=cost_fn,
                optimizer=optimizer,
            )
            self.round_metrics.training_step_durations_s.append(
                time.perf_counter() - step_started
            )
            if scheduler is not None:
                scheduler.step()
            if (step_index + 1) % _STEP_LOG_INTERVAL == 0:
                self._write_training_step_log(self._round_index + 1)
            self._log_training_progress(
                step_number=step_index + 1,
                progress_interval=progress_interval,
                generated_count=generated_count,
                valid_count=valid_count,
                synthesizable_count=synthesizable_count,
                positive_buffer=positive_buffer,
                negative_buffer=negative_buffer,
            )

    def _train_step(
        self,
        *,
        model: S3GFNModel,
        synthesizability: SAScoreSynthesizability,
        positive_buffer: ReplayBuffer,
        negative_buffer: ReplayBuffer | None,
        molecule_chem: Any,
        acquisition: Any,
        cost_fn: Callable[[Sequence[Candidate]], list[float]] | None,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[int, int, int, float | None, float | None, float | None]:
        """Generate one batch and apply on-policy and replay updates."""
        generated = model.generate(
            count=self.batch_size,
            max_length=self.max_length,
            temperature=self.sampling_temperature,
        )
        self.round_metrics.record_reject_count(
            "unterminated",
            self.batch_size - len(generated.smiles),
            phase="train",
        )
        prepared = self._prepare_batch(
            model=model,
            smiles=generated.smiles,
            fidelity_indices=generated.fidelity_indices,
            synthesizability=synthesizability,
            molecule_chem=molecule_chem,
            acquisition=acquisition,
            cost_fn=cost_fn,
            # Only the training path supplies these, so only here do invalid
            # generations reach the negative buffer. See
            # _update_generated_batch for why they belong there.
            generated_input_ids=generated.input_ids,
        )
        self._last_gradient_norm = None
        online_loss = self._update_generated_batch(
            model=model,
            prepared=prepared,
            positive_buffer=positive_buffer,
            negative_buffer=negative_buffer,
            optimizer=optimizer,
        )
        online_gradient_norm = self._last_gradient_norm
        # Read only when this step's on-policy loss ran, so a step that produced
        # no synthesizable molecule does not repeat the previous step's reading.
        on_policy_diagnostics = (
            getattr(model, "last_on_policy_diagnostics", None)
            if online_loss is not None
            else None
        )
        self._last_gradient_norm = None
        replay_loss = None
        auxiliary_loss = None
        if prepared.smiles:
            replay_loss, auxiliary_loss = self._update_replay_batch(
                model=model,
                positive_buffer=positive_buffer,
                negative_buffer=negative_buffer,
                optimizer=optimizer,
            )
        replay_gradient_norm = self._last_gradient_norm
        self.round_metrics.record_training_step(
            generated_count=self.batch_size,
            valid_count=len(prepared.smiles),
            synthesizable_count=sum(prepared.synthesizable),
            online_loss=online_loss,
            replay_loss=replay_loss,
            auxiliary_loss=auxiliary_loss,
            # Under VarGrad the parameter never moves; what the loss used is
            # the normalizer the batch implied, which is the informative one
            # and is also what initial_log_z should be set to under RTB.
            # getattr keeps this working for any model exposing only log_z.
            log_z=getattr(
                model,
                "effective_log_z",
                float(model.log_z.detach().item()),
            ),
            raw_reward_scores=prepared.reward_scores.detach().cpu().tolist(),
            acq_scores=prepared.acq_scores,
            # Only `power` takes the log and clips it, so only there do the
            # data files record the unclipped log in place of the reward
            # columns. Other shapes may score negative, which has no log.
            log_scores=(
                prepared.log_scores if self.reward_transform == "power" else None
            ),
            log_score_column=getattr(
                acquisition, "log_score_column", "log_acquisition"
            ),
            # The molecules themselves, so the round's exploration survives
            # the run: the policy is not checkpointed and the 100k pool is
            # only a post-training snapshot.
            smiles=prepared.smiles,
            # Canonical SMILES, so a repeat is the same molecule: this is the only
            # per-step reading of mode collapse that keeps validity high.
            unique_count=len(set(prepared.smiles)),
            desalted_count=(
                prepared.desalted_count if self.desalt_largest_fragment else None
            ),
            beta=self.beta,
            on_policy_diagnostics=on_policy_diagnostics,
            # Only `power` logs the score, so only there is the floor on the
            # scale the post-transform scores are on. Rounded to the precision
            # those are stored in: a floor that rounds up there would otherwise
            # leave every clipped molecule reading as above it.
            log_score_floor=(
                torch.tensor(
                    self.log_score_floor, dtype=prepared.reward_scores.dtype
                ).item()
                if self.reward_transform == "power"
                and self.log_score_floor is not None
                else None
            ),
            online_gradient_norm=online_gradient_norm,
            replay_gradient_norm=replay_gradient_norm,
            gradient_clip_norm=self.gradient_clip_norm,
        )
        return (
            self.batch_size,
            len(prepared.smiles),
            sum(prepared.synthesizable),
            online_loss,
            replay_loss,
            auxiliary_loss,
        )

    def _update_generated_batch(
        self,
        *,
        model: S3GFNModel,
        prepared: _PreparedMoleculeBatch,
        positive_buffer: ReplayBuffer,
        negative_buffer: ReplayBuffer | None,
        optimizer: torch.optim.Optimizer,
    ) -> float | None:
        """Store generated trajectories and apply the on-policy update."""
        positive_mask = torch.tensor(
            prepared.synthesizable,
            dtype=torch.bool,
            device=prepared.input_ids.device,
        )
        negative_mask = ~positive_mask
        positive_smiles = tuple(
            smiles
            for smiles, is_positive in zip(
                prepared.smiles,
                prepared.synthesizable,
            )
            if is_positive
        )
        online_loss = None
        if positive_smiles:
            positive_input_ids = prepared.input_ids[positive_mask]
            positive_reward_scores = prepared.reward_scores[positive_mask]
            positive_fidelity_indices = (
                None
                if prepared.fidelity_indices is None
                else prepared.fidelity_indices[positive_mask]
            )
            positive_buffer.add_batch(
                positive_input_ids,
                positive_smiles,
                positive_reward_scores,
                fidelity_indices=positive_fidelity_indices,
            )
            online_loss = self._optimize(
                optimizer,
                model.on_policy_loss(
                    positive_input_ids,
                    positive_reward_scores,
                    self.beta,
                    fidelity_indices=positive_fidelity_indices,
                ),
                model,
            )

        negative_smiles = tuple(
            smiles
            for smiles, is_positive in zip(
                prepared.smiles,
                prepared.synthesizable,
            )
            if not is_positive
        )
        if negative_buffer is not None and negative_smiles:
            negative_buffer.add_batch(
                prepared.input_ids[negative_mask],
                negative_smiles,
                prepared.reward_scores[negative_mask],
                fidelity_indices=(
                    None
                    if prepared.fidelity_indices is None
                    else prepared.fidelity_indices[negative_mask]
                ),
            )

        # INVALID generations go in too, not only the SA failures above.
        #
        # Until this existed, a molecule RDKit could not parse was dropped in
        # _canonicalize_batch and entered neither buffer nor any loss term, so
        # the objective applied NO cost to producing one -- the policy paid only
        # in fewer usable trajectories per step. On the floor -1000 arm with the
        # fine-tuned prior that meant roughly 50 of 64 generations per step
        # carrying no corrective gradient while validity fell from 0.83 to 0.14.
        #
        # They can only be negatives: an unparseable string has no acquisition
        # score, so it has no reward and could never sit on the positive side.
        # That is exactly what the auxiliary contrastive loss needs -- its
        # docstring states negative sequences do not need reward scores, since
        # it only evaluates their trajectory log-probability -- so a reward of
        # 0.0 is a placeholder the loss never reads, and add_batch requires
        # merely that it be finite.
        #
        # Two properties of ReplayBuffer make this safe. The negative buffer is
        # FIFO, and only the "reward" policy calls Chem.MolFromSmiles and
        # rejects what will not parse; FIFO stores the row as given. And
        # deduplication is on the string, so the raw generated text is what
        # distinguishes these entries -- an empty or whitespace string is
        # silently refused by _add, which is the desired outcome for an
        # unterminated generation.
        #
        # NOTE ON SCALE: this raises the negative set from ~2 per batch to ~50
        # on a collapsing arm, so the aux term's magnitude changes by more than
        # an order of magnitude at a FIXED aux_coefficient, and the 6400-entry
        # FIFO now turns over every ~128 steps rather than effectively never.
        # aux_coefficient was tuned when only SA failures landed here and very
        # likely needs rescanning; a run with this change is not directly
        # comparable to one without at the same coefficient.
        if (
            negative_buffer is not None
            and prepared.invalid_input_ids is not None
            and prepared.invalid_smiles
        ):
            negative_buffer.add_batch(
                prepared.invalid_input_ids,
                prepared.invalid_smiles,
                # Placeholder: never read, because the contrastive loss uses
                # only the trajectory log-probabilities of its negatives.
                torch.zeros(
                    len(prepared.invalid_smiles),
                    dtype=torch.float32,
                    device=prepared.invalid_input_ids.device,
                ),
            )
        return online_loss

    def _update_replay_batch(
        self,
        *,
        model: S3GFNModel,
        positive_buffer: ReplayBuffer,
        negative_buffer: ReplayBuffer | None,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[float | None, float | None]:
        """Sample replay data and apply the replay loss when available."""
        if len(positive_buffer) < self.replay_batch_size:
            return None, None

        positive_replay = positive_buffer.sample(
            count=min(self.replay_batch_size, len(positive_buffer)),
            device=self.device,
            dtype=torch.float32,
            **_POSITIVE_REPLAY_SAMPLING,
        )
        negative_replay = None
        if (
            negative_buffer is not None
            and len(negative_buffer) >= self.replay_batch_size
        ):
            negative_replay = negative_buffer.sample(
                count=self.replay_batch_size,
                device=self.device,
                dtype=torch.float32,
                **_NEGATIVE_REPLAY_SAMPLING,
            )
        loss = model.replay_loss(
            positive_input_ids=positive_replay.input_ids,
            reward_scores=positive_replay.reward_scores,
            beta=self.beta,
            negative_input_ids=(
                None if negative_replay is None else negative_replay.input_ids
            ),
            aux_coefficient=self.aux_coefficient,
            positive_fidelity_indices=positive_replay.fidelity_indices,
            negative_fidelity_indices=(
                None if negative_replay is None else negative_replay.fidelity_indices
            ),
        )
        optimized_loss = self._optimize(
            optimizer,
            loss,
            model,
        )
        return optimized_loss, getattr(model, "last_auxiliary_loss", None)

    def _prepare_batch(
        self,
        *,
        model: S3GFNModel,
        smiles: Sequence[str],
        fidelity_indices: Tensor | None,
        synthesizability: SAScoreSynthesizability,
        molecule_chem: Any,
        acquisition: Any,
        cost_fn: Callable[[Sequence[Candidate]], list[float]] | None,
        generated_input_ids: Tensor | None = None,
    ) -> _PreparedMoleculeBatch:
        """Canonicalize, score, encode, and classify one generated batch."""
        (
            canonical_smiles,
            canonical_fidelity_indices,
            rejected_positions,
            desalted_positions,
        ) = self._canonicalize_batch(
            smiles,
            fidelity_indices=fidelity_indices,
            molecule_chem=molecule_chem,
        )

        # The policy's own token ids for the rows RDKit rejected. Sliced from
        # what generate() returned rather than re-encoded, and only when the
        # caller supplied them, so every other call site keeps its old
        # behaviour and gets None.
        #
        # Desalted rows are included: the stripped parent is trained on as a
        # positive, and the salted trajectory the policy really sampled is a
        # negative, so the contrastive term can penalize the tail itself.
        negative_positions = tuple(sorted((*rejected_positions, *desalted_positions)))
        invalid_input_ids: Tensor | None = None
        invalid_smiles: tuple[str, ...] = ()
        if generated_input_ids is not None and negative_positions:
            invalid_input_ids = generated_input_ids[
                torch.tensor(
                    negative_positions,
                    dtype=torch.long,
                    device=generated_input_ids.device,
                )
            ]
            invalid_smiles = tuple(smiles[index] for index in negative_positions)

        if not canonical_smiles:
            empty_ids = model.encode_smiles([])
            return _PreparedMoleculeBatch(
                smiles=(),
                input_ids=empty_ids,
                reward_scores=torch.empty(
                    0,
                    dtype=torch.float32,
                    device=empty_ids.device,
                ),
                acq_scores=(),
                synthesizable=(),
                fidelity_indices=canonical_fidelity_indices,
                invalid_input_ids=invalid_input_ids,
                invalid_smiles=invalid_smiles,
                desalted_count=0,
            )

        candidates = [
            Candidate(x=canonical, fidelity=fidelity)
            for canonical, fidelity in zip(
                canonical_smiles,
                self._resolve_fidelity_values(
                    canonical_fidelity_indices,
                    count=len(canonical_smiles),
                ),
            )
        ]
        acq_scores, raw_scores, log_scores = _score_candidates(
            acquisition,
            candidates,
            cost_fn=cost_fn,
            transform=self.reward_transform,
            log_score_floor=self.log_score_floor,
        )

        input_ids = model.encode_smiles(canonical_smiles)
        labels = synthesizability.classify_batch(canonical_smiles)
        return _PreparedMoleculeBatch(
            smiles=tuple(canonical_smiles),
            input_ids=input_ids,
            reward_scores=torch.tensor(
                raw_scores,
                # Keep acquisition scores precise independently of model dtype.
                dtype=torch.float32,
                device=input_ids.device,
            ),
            acq_scores=tuple(acq_scores),
            log_scores=tuple(log_scores),
            synthesizable=tuple(labels),
            fidelity_indices=canonical_fidelity_indices,
            invalid_input_ids=invalid_input_ids,
            invalid_smiles=invalid_smiles,
            desalted_count=len(desalted_positions),
        )

    def _canonicalize_batch(
        self,
        smiles: Sequence[str],
        *,
        fidelity_indices: Tensor | None,
        molecule_chem: Any,
    ) -> tuple[tuple[str, ...], Tensor | None, tuple[int, ...], tuple[int, ...]]:
        """Return valid canonical SMILES, aligned action indices, and rejects.

        The third element holds the positions in ``smiles`` that failed to
        parse. Callers need them to recover the policy's own token ids for the
        rejected rows, which are otherwise discarded here and so reach no
        buffer and no loss term.

        The fourth holds the positions that were kept only after desalting. Those
        rows are in the first element as their stripped parent; the positions let
        the caller recover the salted trajectory the policy actually sampled.
        Empty unless ``desalt_largest_fragment`` is on.
        """
        # Validate alignment before filtering; retained indices are remapped below.
        self._resolve_fidelity_values(fidelity_indices, count=len(smiles))
        canonical_smiles: list[str] = []
        retained_fidelity_indices: list[int] = []
        rejects: list[tuple[str, str]] = []
        rejected_positions: list[int] = []
        desalted_positions: list[int] = []
        for index, generated_smiles in enumerate(smiles):
            canonical, reason = _canonicalize_with_reason(
                generated_smiles,
                molecule_chem=molecule_chem,
                desalt=self.desalt_largest_fragment,
            )
            if canonical is None:
                rejects.append((reason or "parse_error", generated_smiles))
                rejected_positions.append(index)
            else:
                if reason == "desalted":
                    # Counted and sampled like a reject so the tail rate is
                    # visible, but the molecule itself is kept below.
                    rejects.append(("desalted", generated_smiles))
                    desalted_positions.append(index)
                canonical_smiles.append(canonical)
                if fidelity_indices is not None:
                    retained_fidelity_indices.append(
                        int(fidelity_indices[index].item())
                    )
        self._record_rejects(rejects, phase="train")
        return (
            tuple(canonical_smiles),
            (
                None
                if fidelity_indices is None
                else torch.tensor(
                    retained_fidelity_indices,
                    dtype=torch.long,
                    device=fidelity_indices.device,
                )
            ),
            tuple(rejected_positions),
            tuple(desalted_positions),
        )

    def _resolve_fidelity_values(
        self,
        fidelity_indices: Tensor | None,
        *,
        count: int,
    ) -> tuple[int, ...]:
        """Map optional action indices to configured fidelity values."""
        if count == 0 and fidelity_indices is None:
            return ()
        if fidelity_indices is None:
            if len(self.fidelities) > 1:
                raise ValueError(
                    "Multi-fidelity generation must return fidelity action indices."
                )
            return (self.fidelities[0],) * count
        if fidelity_indices.ndim != 1 or fidelity_indices.shape[0] != count:
            raise ValueError("Fidelity indices must align with generated molecules.")
        if fidelity_indices.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise TypeError("Fidelity indices must contain integer action indices.")
        indices = fidelity_indices.detach().to(device="cpu", dtype=torch.long)
        if indices.numel() and (
            bool(torch.any(indices < 0))
            or bool(torch.any(indices >= len(self.fidelities)))
        ):
            raise ValueError("Generated fidelity indices contain an unknown action.")
        return tuple(self.fidelities[int(index)] for index in indices)

    def _generate_final_candidates(
        self,
        *,
        model: S3GFNModel,
        molecule_chem: Any,
    ) -> list[Candidate]:
        """Generate ``n_samples`` unique canonical candidates, or a partial pool.

        Stops as soon as ``n_samples`` are collected. If the attempt cap is hit
        first, a pool of at least ``min_pool_size`` is returned with a warning,
        and anything smaller raises ``RuntimeError``; with ``min_pool_size``
        unset any shortfall raises.
        """
        self.round_metrics.pool_target = self.n_samples
        model.policy.eval()
        model.prior.eval()
        candidates: list[Candidate] = []
        seen_smiles: set[str] = set()
        generated_attempts = 0
        max_attempts = self.max_generation_attempts
        batch_index = 0
        _logger.info(
            "Generating %d final candidate(s), with at most %d model attempts.",
            self.n_samples,
            max_attempts,
        )

        while len(candidates) < self.n_samples and generated_attempts < max_attempts:
            batch_index += 1
            remaining_attempts = max_attempts - generated_attempts
            current_batch_size = min(
                self.effective_generation_batch_size,
                remaining_attempts,
            )
            generated = model.generate(
                count=current_batch_size,
                max_length=self.max_length,
                temperature=self.sampling_temperature,
            )
            batch_attempts = current_batch_size
            generated_attempts += batch_attempts
            unterminated_count = current_batch_size - len(generated.smiles)
            valid_count, invalid_count, duplicate_count = self._process_candidate_batch(
                smiles=generated.smiles,
                fidelity_indices=generated.fidelity_indices,
                candidates=candidates,
                seen_smiles=seen_smiles,
                molecule_chem=molecule_chem,
            )
            invalid_count += unterminated_count
            # No string to keep: `generate` drops these before decoding, so
            # they are counted here and never reach the reservoir.
            self.round_metrics.record_reject_count(
                "unterminated",
                unterminated_count,
                phase="generation",
            )
            self.round_metrics.record_generation_batch(
                attempts=batch_attempts,
                invalid_count=invalid_count,
                duplicate_count=duplicate_count,
            )
            self._log_final_batch_progress(
                batch_index=batch_index,
                generated_attempts=generated_attempts,
                max_attempts=max_attempts,
                valid_count=valid_count,
                invalid_count=invalid_count,
                duplicate_count=duplicate_count,
                candidate_count=len(candidates),
            )

        if len(candidates) != self.n_samples:
            carry_forward = (
                self.min_pool_size is not None and len(candidates) >= self.min_pool_size
            )
            if not carry_forward:
                _logger.error(
                    "Final candidate generation stopped at %d/%d unique candidate(s) "
                    "after %d attempts.",
                    len(candidates),
                    self.n_samples,
                    generated_attempts,
                )
                floor = (
                    ""
                    if self.min_pool_size is None
                    else f" (below min_pool_size={self.min_pool_size})"
                )
                raise RuntimeError(
                    f"S3GFNSampler generated {len(candidates)} valid unique molecules "
                    f"after {generated_attempts} attempts; requested "
                    f"{self.n_samples}{floor}."
                )
            _logger.warning(
                "Final candidate generation hit the %d-attempt cap with %d/%d "
                "unique candidate(s); carrying the partial pool forward "
                "(min_pool_size=%d). A capped round means the policy is "
                "repeating itself: %d of the attempts were duplicates and %d "
                "invalid.",
                max_attempts,
                len(candidates),
                self.n_samples,
                self.min_pool_size,
                self.round_metrics.generation_duplicates,
                self.round_metrics.generation_invalid,
            )
        self.round_metrics.record_final_candidates(candidates)
        _logger.info(
            "Final candidate generation complete: %d unique candidate(s).",
            len(candidates),
        )
        return candidates

    def _process_candidate_batch(
        self,
        *,
        smiles: Sequence[str],
        fidelity_indices: Tensor | None,
        candidates: list[Candidate],
        seen_smiles: set[str],
        molecule_chem: Any,
    ) -> tuple[int, int, int]:
        """Validate a generation batch and append new candidates.

        Returns ``(valid, invalid, duplicate)`` counts for progress logging.
        """
        invalid_count = 0
        duplicate_count = 0
        valid_count = 0
        rejects: list[tuple[str, str]] = []
        fidelity_values = self._resolve_fidelity_values(
            fidelity_indices,
            count=len(smiles),
        )
        for index, generated_smiles in enumerate(smiles):
            canonical, reason = _canonicalize_with_reason(
                generated_smiles,
                molecule_chem=molecule_chem,
                desalt=self.desalt_largest_fragment,
            )
            if canonical is None:
                invalid_count += 1
                rejects.append((reason or "parse_error", generated_smiles))
                continue
            if reason == "desalted":
                rejects.append(("desalted", generated_smiles))
            if canonical in seen_smiles:
                duplicate_count += 1
                rejects.append(("duplicate", generated_smiles))
                continue

            valid_count += 1
            candidates.append(Candidate(x=canonical, fidelity=fidelity_values[index]))
            seen_smiles.add(canonical)
            if len(candidates) == self.n_samples:
                break

        self._record_rejects(rejects, phase="generation")
        return valid_count, invalid_count, duplicate_count

    def _log_final_batch_progress(
        self,
        *,
        batch_index: int,
        generated_attempts: int,
        max_attempts: int,
        valid_count: int,
        invalid_count: int,
        duplicate_count: int,
        candidate_count: int,
    ) -> None:
        """Log final-generation progress at bounded intervals."""
        if not (
            batch_index <= 3
            or batch_index % 5 == 0
            or candidate_count == self.n_samples
        ):
            return
        _logger.info(
            "Final candidate batch %d: %d/%d unique candidate(s), "
            "attempts=%d/%d, valid=%d, invalid=%d, duplicate=%d.",
            batch_index,
            candidate_count,
            self.n_samples,
            generated_attempts,
            max_attempts,
            valid_count,
            invalid_count,
            duplicate_count,
        )

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer
    ) -> torch.optim.lr_scheduler.LambdaLR | None:
        """Build the optional linear warmup/decay scheduler."""
        if self.num_warmup_steps == 0:
            return None
        get_linear_schedule_with_warmup = require_linear_schedule_with_warmup()
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.num_warmup_steps,
            num_training_steps=self.n_train_steps,
        )

    def _optimize(
        self,
        optimizer: torch.optim.Optimizer,
        loss: Tensor | None,
        model: S3GFNModel,
    ) -> float | None:
        """Apply one guarded optimizer update with gradient clipping."""
        if loss is None or not loss.requires_grad:
            return None
        loss_value = float(loss.detach().item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimized_parameters = list(model.policy.parameters())
        if model.fidelity_head is not None:
            optimized_parameters.extend(model.fidelity_head.parameters())
        if self.loss != "vargrad":
            # VarGrad never gives log_z a gradient; including it would only
            # dilute the reported pre-clip norm with a constant zero.
            optimized_parameters.append(model.log_z)
        # clip_grad_norm_ returns the norm as it was before clipping: above
        # gradient_clip_norm, the clip rather than the learning rate set this step.
        self._last_gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(
                optimized_parameters,
                self.gradient_clip_norm,
            )
        )
        optimizer.step()
        return loss_value

    def _write_reject_log(self, round_number: int) -> None:
        """Write the round's sampled rejects, never failing the round for it."""
        if self.reject_log_path is None:
            return
        try:
            write_reject_log(
                self.round_metrics,
                self.reject_log_path,
                round_index=round_number,
            )
        except OSError as error:
            _logger.warning("Could not write the reject log: %s", error)

    def _write_training_logs(self, round_number: int) -> None:
        """Write the round's training molecules and per-step series.

        Never fails the round: these are a record of a round that has already
        happened, and its metrics, figures and pool are already safe.
        """
        for path, writer, label in (
            (self.training_sample_log_path, write_training_samples_log, "samples"),
            (self.training_step_log_path, write_training_steps_log, "steps"),
        ):
            if path is None:
                continue
            try:
                writer(self.round_metrics, path, round_index=round_number)
            except (OSError, ValueError) as error:
                _logger.warning(
                    "Could not write the training %s log: %s", label, error
                )

    def _write_training_step_log(self, round_number: int) -> None:
        """Rewrite the per-step log partway through training.

        Never fails the round: the whole series is written again when the round
        finishes.
        """
        if self.training_step_log_path is None:
            return
        try:
            write_training_steps_log(
                self.round_metrics,
                self.training_step_log_path,
                round_index=round_number,
                log_level=logging.DEBUG,
            )
        except (OSError, ValueError) as error:
            _logger.warning("Could not write the training steps log: %s", error)

    def _write_prior_score_log(
        self,
        round_number: int,
        log_scores: Sequence[float],
        *,
        column: str,
    ) -> None:
        """Write the prior's log scores, never failing the round for it."""
        if self.prior_score_log_path is None:
            return
        assert self._prior_candidates is not None
        try:
            write_prior_score_log(
                [str(candidate.x) for candidate in self._prior_candidates],
                log_scores,
                self.prior_score_log_path,
                round_index=round_number,
                column=column,
            )
        except OSError as error:
            _logger.warning("Could not write the prior score log: %s", error)

    def _write_generation_summary(
        self,
        round_number: int,
        *,
        generation_elapsed_s: float,
    ) -> None:
        """Write the round's generation and training counts, never failing the round."""
        if self.generation_summary_path is None:
            return
        try:
            write_generation_summary(
                self.round_metrics,
                self.generation_summary_path,
                round_index=round_number,
                n_samples=self.n_samples,
                max_attempts=self.max_generation_attempts,
                generation_elapsed_s=generation_elapsed_s,
            )
        except (OSError, ValueError) as error:
            _logger.warning("Could not write the generation summary: %s", error)

    def _write_pool_log(
        self,
        round_number: int,
        candidates: Sequence[Candidate],
    ) -> None:
        """Write the generated pool, never failing the round for it."""
        if self.pool_log_path is None or not candidates:
            return
        try:
            write_pool_log(
                candidates,
                self.pool_log_path,
                round_index=round_number,
            )
        except OSError as error:
            _logger.warning("Could not write the candidate pool: %s", error)

    def _record_rejects(
        self,
        rejects: Sequence[tuple[str, str]],
        *,
        phase: str,
    ) -> None:
        """Forward one batch's rejects to the round's accumulator."""
        if not rejects:
            return
        self.round_metrics.record_rejects(
            rejects,
            phase=phase,
            reservoir_size=self.reject_sample_size,
            rng=self._reject_rng,
        )

    def _set_round_seed(self) -> None:
        """Seed Python, PyTorch, and CUDA for the current round."""
        seed = self.seed + self._round_index
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _largest_fragment_smiles(molecule: Any, *, molecule_chem: Any) -> str | None:
    """Return the canonical SMILES of the fragment with the most heavy atoms.

    Ties go to the lexicographically smaller canonical string, so the choice
    never depends on the order RDKit lists the fragments in. Fragments with no
    heavy atom (a lone ``[H]``) are never chosen; ``None`` means nothing was
    left to keep.
    """
    try:
        fragments = molecule_chem.GetMolFrags(molecule, asMols=True)
    except (ValueError, RuntimeError):
        return None
    best_key: tuple[int, str] | None = None
    best_text: str | None = None
    for fragment in fragments:
        heavy_atoms = fragment.GetNumHeavyAtoms()
        if heavy_atoms == 0:
            continue
        try:
            text = molecule_chem.MolToSmiles(fragment, **_CANONICAL_SMILES_OPTIONS)
        except (TypeError, ValueError, RuntimeError):
            continue
        if not text or "." in text:
            continue
        key = (-heavy_atoms, text)
        if best_key is None or key < best_key:
            best_key, best_text = key, text
    return best_text


def _canonicalize_with_reason(
    smiles: str,
    *,
    molecule_chem: Any,
    desalt: bool = False,
) -> tuple[str | None, str | None]:
    """Return a canonical connected SMILES and why it was rejected.

    Exactly one element is ``None``: a string with no reason on success, or a
    reason with no string on rejection. The one exception is a desalted
    success, which returns both: ``(parent, "desalted")``. Callers that only
    test ``canonical is None`` keep working unchanged.

    The reasons distinguish the three rejection paths that
    :func:`_canonicalize_to_smiles` collapses into a single ``None``. Two of
    them are silent in the RDKit log -- ``empty`` never reaches the parser, and
    ``disconnected`` parses successfully -- so counting them is the only way to
    see them at all.

    Parameters
    ----------
    smiles : str
        Raw decoded SMILES from the policy.
    molecule_chem : Any
        RDKit ``Chem`` module.
    desalt : bool, optional
        Keep the largest fragment of a multi-fragment molecule instead of
        rejecting it as ``"disconnected"``.

    Returns
    -------
    tuple of (str or None, str or None)
        ``(canonical, None)`` when the molecule is usable, ``(parent,
        "desalted")`` when ``desalt`` reduced it to its largest fragment,
        otherwise ``(None, reason)`` with reason one of ``"empty"``,
        ``"parse_error"``, or ``"disconnected"``.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "empty"
    molecule = molecule_chem.MolFromSmiles(smiles.strip())
    if molecule is None:
        return None, "parse_error"
    try:
        canonical = molecule_chem.MolToSmiles(molecule, **_CANONICAL_SMILES_OPTIONS)
    except (TypeError, ValueError, RuntimeError):
        return None, "parse_error"
    if not canonical:
        return None, "parse_error"
    # Parses cleanly, so RDKit logs nothing: salts and multi-fragment spam land
    # here and are invisible in the run's stderr.
    if "." in canonical:
        if desalt:
            parent = _largest_fragment_smiles(molecule, molecule_chem=molecule_chem)
            if parent is not None:
                return parent, "desalted"
        return None, "disconnected"
    return canonical, None


def _canonicalize_to_smiles(
    smiles: str,
    *,
    molecule_chem: Any,
) -> str | None:
    """Return a canonical connected SMILES, or ``None`` if invalid."""
    canonical, _ = _canonicalize_with_reason(smiles, molecule_chem=molecule_chem)
    return canonical


def _acquisition_values_and_logs(
    acquisition: Any,
    candidates: Sequence[Candidate],
    *,
    cost_fn: Callable[[Sequence[Candidate]], list[float]] | None,
) -> tuple[list[float], list[float]]:
    """Return each candidate's acquisition score and its log from one pass.

    The one scoring path shared by the training reward and the reward
    calibration, so the scale a round is calibrated on is the scale it trains on.

    Returns
    -------
    tuple[list[float], list[float]]
        The scores, inverse-cost weighted if asked, and the log scores for the
        round's data files. An acquisition with ``score_with_log`` supplies the
        logs, which may then be unweighted and stay finite where a score
        underflowed; otherwise they are the logarithm of the scores.

    Raises
    ------
    ValueError
        If either count does not match, or any score is not finite.
    """
    arguments = (
        {}
        if cost_fn is None
        else {"cost_weighting": cost_weighting_from_cost_fn(cost_fn)}
    )
    score_with_log = getattr(acquisition, "score_with_log", None)
    if callable(score_with_log):
        scores, logs = score_with_log(candidates, **arguments)
    else:
        scores, logs = acquisition.score(candidates, **arguments), None
    if len(scores) != len(candidates):
        raise ValueError("Acquisition returned a score count that does not align.")
    score_values = [float(score) for score in scores]
    if not all(math.isfinite(score) for score in score_values):
        raise ValueError("Acquisition returned a non-finite score.")
    if logs is None:
        logs = log_of_scores(
            score_values, getattr(acquisition, "score_scale", "value")
        )
    elif len(logs) != len(candidates):
        raise ValueError("Acquisition returned a log score count that does not align.")
    return score_values, [float(log) for log in logs]


def _score_candidates(
    acquisition: Any,
    candidates: Sequence[Candidate],
    *,
    cost_fn: Callable[[Sequence[Candidate]], list[float]] | None,
    transform: RewardTransform,
    log_score_floor: float | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Score candidates, optionally inverse-cost weighted, and shape the reward.

    Returns
    -------
    tuple[list[float], list[float], list[float]]
        The acquisition values exactly as ``acquisition.score`` returned them
        (``acq``), the transformed scores the loss multiplies by ``beta``, and
        the unclipped log scores. ``acq`` is kept because it is a fixed function
        of the molecule while the transformed score changes meaning with the
        transform, so diagnostics can plot progress on one scale whatever the
        reward shape.
    """
    score_values, logs = _acquisition_values_and_logs(
        acquisition, candidates, cost_fn=cost_fn
    )
    return (
        score_values,
        apply_reward_transform(transform, score_values, log_score_floor),
        logs,
    )
