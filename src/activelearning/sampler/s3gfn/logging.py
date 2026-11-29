"""Runtime logging helpers for the S3-GFN sampler."""

from __future__ import annotations

import csv
import gzip
import json
import logging
import math
import os
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from activelearning.sampler.reward_transform import reward_concentration
from activelearning.sampler.s3gfn.replay_buffer import ReplayBuffer
from activelearning.utils.types import Candidate

_logger = logging.getLogger("activelearning.sampler.s3gfn.sampler")


@dataclass
class _RoundMetrics:
    """Accumulate S3-GFN training and generation metrics for one round."""

    generated_counts: list[int] = field(default_factory=list)
    valid_counts: list[int] = field(default_factory=list)
    synthesizable_counts: list[int] = field(default_factory=list)
    online_rtb_losses: list[float | None] = field(default_factory=list)
    replay_losses: list[float | None] = field(default_factory=list)
    auxiliary_losses: list[float | None] = field(default_factory=list)
    log_z_values: list[float] = field(default_factory=list)
    raw_reward_scores: list[float] = field(default_factory=list)
    raw_reward_means: list[float] = field(default_factory=list)
    raw_reward_maxes: list[float] = field(default_factory=list)
    # Only the progress line reads these two; they are kept per step beside the
    # mean and max so it can show the spread of a batch rather than one end of
    # it, which is what distinguishes a batch tied on the floor from one that
    # has started to grade.
    raw_reward_mins: list[float] = field(default_factory=list)
    raw_reward_medians: list[float] = field(default_factory=list)
    unique_counts: list[int] = field(default_factory=list)
    # Rows of each step's valid molecules that were reduced to their largest
    # fragment. Appended only when desalting is on, so a run without it writes
    # no column.
    desalted_counts: list[int] = field(default_factory=list)
    # Training-step numbers for the series below, which are recorded only when a
    # step produced valid molecules. Without them a step that yielded nothing
    # would shift every later point one to the left -- worst exactly when
    # validity is collapsing, which is when these curves are read.
    reward_steps: list[int] = field(default_factory=list)
    acq_steps: list[int] = field(default_factory=list)
    acq_maxes: list[float] = field(default_factory=list)
    acq_medians: list[float] = field(default_factory=list)
    acq_mins: list[float] = field(default_factory=list)
    reward_ratio_maxes: list[float] = field(default_factory=list)
    reward_ratio_medians: list[float] = field(default_factory=list)
    reward_ratio_mins: list[float] = field(default_factory=list)
    reward_effective_supports: list[float] = field(default_factory=list)
    # Recorded only on steps whose on-policy update ran.
    residual_steps: list[int] = field(default_factory=list)
    residual_means: list[float] = field(default_factory=list)
    residual_stds: list[float] = field(default_factory=list)
    prior_log_ratio_means: list[float] = field(default_factory=list)
    # Recorded only under a fixed log-score floor, on steps with valid molecules.
    above_floor_steps: list[int] = field(default_factory=list)
    above_floor_fractions: list[float] = field(default_factory=list)
    online_gradient_norm_steps: list[int] = field(default_factory=list)
    online_gradient_norms: list[float] = field(default_factory=list)
    replay_gradient_norm_steps: list[int] = field(default_factory=list)
    replay_gradient_norms: list[float] = field(default_factory=list)
    gradient_clip_norm: float | None = None
    training_step_durations_s: list[float] = field(default_factory=list)
    online_updates: int = 0
    replay_updates: int = 0
    generation_attempts: int = 0
    generation_invalid: int = 0
    generation_duplicates: int = 0
    # Why generations were thrown away, by phase. `generation_invalid` counts
    # these together, which cannot say whether validity is lost to truncation,
    # to broken SMILES syntax, or to multi-fragment spam -- three problems with
    # three different fixes.
    reject_counts: dict[str, int] = field(default_factory=dict)
    reject_examples: list[tuple[str, str, str]] = field(default_factory=list)
    _reject_seen: int = 0
    final_candidates: tuple[Candidate, ...] = ()
    positive_buffer_size: int = 0
    negative_buffer_size: int = 0
    training_duration_s: float | None = None
    generation_duration_s: float | None = None
    # The reward scale this round actually trained with when it was derived from
    # a constant K (see reward_calibration.py): beta, the floor, and the prior
    # sample percentiles they came from. None when beta and the floor were fixed
    # in the config, which is the case this series exists to tell apart.
    reward_calibration: dict[str, float | int] | None = None
    # The pool size final generation was asked for, set when it starts. With
    # `final_candidates` it tells a full pool from a partial one carried forward
    # after the attempt cap; None until final generation has begun.
    pool_target: int | None = None
    # Every molecule the policy generated while TRAINING, with the step that
    # produced it and the two scores it was judged by. The 100k pool is one
    # snapshot taken AFTER a round's training; this is what the policy explored
    # while learning, and the policy itself is not checkpointed, so nothing can
    # reproduce it afterwards. 320,000 rows a round at 5,000 steps and a batch
    # of 64, written once per round as gzipped CSV.
    training_sample_steps: list[int] = field(default_factory=list)
    training_sample_smiles: list[str] = field(default_factory=list)
    training_sample_rewards: list[float] = field(default_factory=list)
    training_sample_acqs: list[float] = field(default_factory=list)
    # The unclipped log acquisition, per molecule and summarised per step
    # (against reward_steps). Recorded only when the sampler supplies it; the
    # data files then hold these in place of the clipped reward and the raw
    # acquisition. `log_score_column` names them: log_gibbon under GIBBON.
    log_score_column: str = "log_acquisition"
    training_sample_log_scores: list[float] = field(default_factory=list)
    log_score_means: list[float] = field(default_factory=list)
    log_score_maxes: list[float] = field(default_factory=list)
    log_score_mins: list[float] = field(default_factory=list)
    log_score_medians: list[float] = field(default_factory=list)

    def record_training_step(
        self,
        *,
        generated_count: int,
        valid_count: int,
        synthesizable_count: int,
        online_loss: float | None,
        replay_loss: float | None,
        auxiliary_loss: float | None,
        log_z: float,
        raw_reward_scores: Sequence[float],
        acq_scores: Sequence[float] = (),
        smiles: Sequence[str] = (),
        unique_count: int | None = None,
        desalted_count: int | None = None,
        beta: float = 1.0,
        on_policy_diagnostics: tuple[float, float, float] | None = None,
        log_score_floor: float | None = None,
        online_gradient_norm: float | None = None,
        replay_gradient_norm: float | None = None,
        gradient_clip_norm: float | None = None,
        log_scores: Sequence[float] | None = None,
        log_score_column: str = "log_acquisition",
    ) -> None:
        """Record one training step and its generated-batch statistics.

        Parameters
        ----------
        generated_count : int
            Molecules the policy was asked for in this step.
        valid_count : int
            Molecules that survived canonicalization.
        synthesizable_count : int
            Valid molecules that passed the SA-score threshold.
        online_loss, replay_loss, auxiliary_loss : float or None
            Losses applied in this step, or None where no update ran.
        log_z : float
            The model's learned log-normalizer after the step.
        raw_reward_scores : Sequence[float]
            Post-transform scores, as the loss receives them before ``beta``.
        acq_scores : Sequence[float], optional
            The untransformed acquisition values for the same molecules. Left
            empty the acq trajectory figure is simply not produced.
        unique_count : int, optional
            Distinct canonical SMILES in the step's valid molecules. ``None``
            omits the uniqueness line from the batch-health figure.
        desalted_count : int, optional
            Valid molecules in the step that were reduced to their largest
            fragment. ``None`` (desalting off) records nothing.
        beta : float, optional
            The reward's configured beta, needed because the concentration
            diagnostics describe ``beta * score`` rather than the score itself.
        on_policy_diagnostics : tuple[float, float, float], optional
            The on-policy batch's RTB residual mean, residual standard deviation
            and mean ``log p_policy - log p_prior``, as they stood before the
            step's update. ``None`` when no on-policy update ran.
        log_score_floor : float, optional
            The fixed floor the post-transform scores were clamped to. When
            given, the fraction of the step's molecules strictly above it is
            recorded; ``None`` (the per-batch floor, or a transform that does not
            floor) records nothing.
        online_gradient_norm, replay_gradient_norm : float, optional
            Global gradient norm of each update before clipping, or ``None``
            where that update did not run.
        gradient_clip_norm : float, optional
            The clipping threshold, drawn as a reference line.
        log_scores : Sequence[float], optional
            The unclipped log acquisition of the same molecules as
            ``raw_reward_scores``. When given, the two training data files
            record it in place of the clipped reward and raw acquisition.
        log_score_column : str, optional
            Name of those columns, ``"log_gibbon"`` under GIBBON.

        Raises
        ------
        ValueError
            If ``log_scores`` does not align with ``raw_reward_scores``.
        """
        reward_values = [float(value) for value in raw_reward_scores]
        log_values: list[float] | None = None
        if log_scores is not None:
            log_values = [float(value) for value in log_scores]
            if len(log_values) != len(reward_values):
                raise ValueError("log_scores must align with raw_reward_scores.")
            self.log_score_column = log_score_column
        self.generated_counts.append(generated_count)
        self.valid_counts.append(valid_count)
        self.synthesizable_counts.append(synthesizable_count)
        self.log_z_values.append(log_z)
        # The counters above are appended every step, so their length is the step
        # number that the conditional series below must be plotted against.
        step_number = len(self.generated_counts)
        self.raw_reward_scores.extend(reward_values)
        # Aligned with reward_values by construction: both come from the same
        # prepared batch. Recorded only when all three line up, because a
        # misaligned row would attribute one molecule's reward to another and
        # nothing downstream could detect it.
        if smiles and len(smiles) == len(reward_values):
            acq_values = [float(value) for value in acq_scores]
            if len(acq_values) != len(reward_values):
                acq_values = [float("nan")] * len(reward_values)
            self.training_sample_steps.extend([step_number] * len(reward_values))
            self.training_sample_smiles.extend(str(value) for value in smiles)
            self.training_sample_rewards.extend(reward_values)
            self.training_sample_acqs.extend(acq_values)
            if log_values is not None:
                self.training_sample_log_scores.extend(log_values)
        if reward_values:
            self.reward_steps.append(step_number)
            if log_values is not None:
                self.log_score_means.append(_mean(log_values))
                self.log_score_maxes.append(max(log_values))
                self.log_score_mins.append(min(log_values))
                self.log_score_medians.append(_median(log_values))
            self.raw_reward_means.append(_mean(reward_values))
            self.raw_reward_maxes.append(max(reward_values))
            self.raw_reward_mins.append(min(reward_values))
            self.raw_reward_medians.append(_median(reward_values))
            concentration = reward_concentration(reward_values, beta)
            self.reward_ratio_maxes.append(concentration.ratio_max)
            self.reward_ratio_medians.append(concentration.ratio_median)
            self.reward_ratio_mins.append(concentration.ratio_min)
            self.reward_effective_supports.append(concentration.effective_support)
            if log_score_floor is not None:
                self.above_floor_steps.append(step_number)
                self.above_floor_fractions.append(
                    sum(1 for value in reward_values if value > log_score_floor)
                    / len(reward_values)
                )
        if on_policy_diagnostics is not None:
            residual_mean, residual_std, log_ratio_mean = on_policy_diagnostics
            self.residual_steps.append(step_number)
            self.residual_means.append(float(residual_mean))
            self.residual_stds.append(float(residual_std))
            self.prior_log_ratio_means.append(float(log_ratio_mean))
        if online_gradient_norm is not None:
            self.online_gradient_norm_steps.append(step_number)
            self.online_gradient_norms.append(float(online_gradient_norm))
        if replay_gradient_norm is not None:
            self.replay_gradient_norm_steps.append(step_number)
            self.replay_gradient_norms.append(float(replay_gradient_norm))
        if gradient_clip_norm is not None:
            self.gradient_clip_norm = float(gradient_clip_norm)
        acq_values = [float(value) for value in acq_scores]
        if acq_values:
            self.acq_steps.append(step_number)
            self.acq_maxes.append(max(acq_values))
            self.acq_medians.append(_median(acq_values))
            self.acq_mins.append(min(acq_values))
        if unique_count is not None:
            self.unique_counts.append(int(unique_count))
        if desalted_count is not None:
            self.desalted_counts.append(int(desalted_count))
        self.online_rtb_losses.append(online_loss)
        if online_loss is not None:
            self.online_updates += 1
        self.replay_losses.append(replay_loss)
        if replay_loss is not None:
            self.replay_updates += 1
        self.auxiliary_losses.append(auxiliary_loss)

    def record_generation_batch(
        self,
        *,
        attempts: int,
        invalid_count: int,
        duplicate_count: int,
    ) -> None:
        """Record rejection counts from one final-generation batch."""
        self.generation_attempts += attempts
        self.generation_invalid += invalid_count
        self.generation_duplicates += duplicate_count

    def record_rejects(
        self,
        rejects: Sequence[tuple[str, str]],
        *,
        phase: str,
        reservoir_size: int,
        rng: random.Random,
    ) -> None:
        """Count rejected generations and keep a uniform sample of them.

        Counting is exact. The retained strings are a reservoir sample over
        every reject in the round, so the examples stay representative as the
        reject rate changes rather than over-representing the first batches.

        Parameters
        ----------
        rejects : Sequence of (str, str)
            ``(reason, smiles)`` pairs for one batch. The SMILES is the raw
            decoded string, before canonicalization.
        phase : str
            Where the reject came from, ``"train"`` or ``"generation"``.
        reservoir_size : int
            Maximum examples retained across the whole round. Zero keeps counts
            only.
        rng : random.Random
            Seeded generator, so a rerun samples the same examples.
        """
        for reason, smiles in rejects:
            key = f"{phase}/{reason}"
            self.reject_counts[key] = self.reject_counts.get(key, 0) + 1
            if reservoir_size <= 0:
                continue
            self._reject_seen += 1
            record = (phase, reason, smiles)
            if len(self.reject_examples) < reservoir_size:
                self.reject_examples.append(record)
                continue
            index = rng.randrange(self._reject_seen)
            if index < reservoir_size:
                self.reject_examples[index] = record

    def record_reject_count(self, reason: str, count: int, *, phase: str) -> None:
        """Count rejects that carry no string, such as unterminated samples.

        Parameters
        ----------
        reason : str
            Rejection category.
        count : int
            Number of rejects to add. Non-positive counts are ignored.
        phase : str
            Where the reject came from, ``"train"`` or ``"generation"``.
        """
        if count <= 0:
            return
        key = f"{phase}/{reason}"
        self.reject_counts[key] = self.reject_counts.get(key, 0) + count

    def record_final_candidates(self, candidates: Sequence[Candidate]) -> None:
        """Store the candidates returned by the completed round."""
        self.final_candidates = tuple(candidates)


class S3GFNLoggingMixin:
    """Provide runtime logging for :class:`S3GFNSampler`."""

    @property
    def round_metrics(self) -> _RoundMetrics:
        """Return the accumulator for the current sampling round."""
        return self._round_metrics

    def _log_training_progress(
        self,
        *,
        step_number: int,
        progress_interval: int,
        generated_count: int,
        valid_count: int,
        synthesizable_count: int,
        positive_buffer: ReplayBuffer,
        negative_buffer: ReplayBuffer | None,
    ) -> None:
        """Log periodic training counts."""
        if not (
            step_number == 1
            or step_number % progress_interval == 0
            or step_number == self.n_train_steps
        ):
            return
        # The reward series skip a step that produced no valid molecule, so the
        # last entry is this step's only when it was recorded for this step.
        # Printing a stale triple here would be worse than printing none: a
        # batch that graded once and then stopped producing anything valid is
        # exactly the state this line exists to catch.
        round_metrics = self.round_metrics
        if round_metrics.reward_steps and round_metrics.reward_steps[-1] == step_number:
            reward_summary = (
                f"reward min/median/max="
                f"{round_metrics.raw_reward_mins[-1]:.4g}/"
                f"{round_metrics.raw_reward_medians[-1]:.4g}/"
                f"{round_metrics.raw_reward_maxes[-1]:.4g}"
            )
        else:
            reward_summary = "reward min/median/max=n/a"
        _logger.info(
            "S3-GFN training step %d/%d: generated=%d, valid=%d, "
            "invalid=%d, synthesizable=%d, positive_buffer=%d, "
            "negative_buffer=%d, %s.",
            step_number,
            self.n_train_steps,
            generated_count,
            valid_count,
            generated_count - valid_count,
            synthesizable_count,
            len(positive_buffer),
            len(negative_buffer) if negative_buffer is not None else 0,
            reward_summary,
        )

    def drain_round_diagnostics(
        self,
        *,
        include_figures: bool,
        max_points: int,
    ) -> tuple[dict[str, float | int], dict[str, Figure]]:
        """Return and clear the S3-GFN diagnostics for the current AL round."""
        round_metrics = self.round_metrics
        # The sampler owns this; getattr keeps the mixin usable on its own.
        # Resolved once here so every figure shares one window.
        bin_size = _effective_bin_size(
            len(round_metrics.generated_counts),
            getattr(self, "step_bin_size", 1),
        )
        try:
            if not _has_round_data(round_metrics):
                return {}, {}
            generated_total = sum(round_metrics.generated_counts)
            valid_total = sum(round_metrics.valid_counts)
            synthesizable_total = sum(round_metrics.synthesizable_counts)
            final_candidate_count = len(round_metrics.final_candidates)
            generation_attempts = round_metrics.generation_attempts
            metrics: dict[str, float | int] = {
                "sampler/s3gfn/train/online_updates": round_metrics.online_updates,
                "sampler/s3gfn/train/replay_updates": round_metrics.replay_updates,
                "sampler/s3gfn/train/generated_total": generated_total,
                "sampler/s3gfn/train/valid_total": valid_total,
                "sampler/s3gfn/train/synthesizable_total": synthesizable_total,
                "sampler/s3gfn/train/validity_rate": _safe_ratio(
                    valid_total, generated_total
                ),
                "sampler/s3gfn/train/synthesizable_rate": _safe_ratio(
                    synthesizable_total, valid_total
                ),
                "sampler/s3gfn/train/positive_buffer": round_metrics.positive_buffer_size,
                "sampler/s3gfn/train/negative_buffer": round_metrics.negative_buffer_size,
                "sampler/s3gfn/generation/attempts": generation_attempts,
                "sampler/s3gfn/generation/pool_size": final_candidate_count,
                "sampler/s3gfn/generation/yield": _safe_ratio(
                    final_candidate_count, generation_attempts
                ),
                "sampler/s3gfn/generation/invalid_rate": _safe_ratio(
                    round_metrics.generation_invalid, generation_attempts
                ),
            }
            # No `generation/duplicate_rate`: it was the same quantity as
            # `generation/reject_rate/duplicate` below, over the same
            # denominator, and the two counters are incremented on adjacent
            # lines of one branch.
            # Split the single invalid_rate into the reasons behind it. Each
            # phase is normalised by its own denominator: training generates
            # `generated_total` strings, final sampling makes
            # `generation_attempts`.
            reject_counts = dict(round_metrics.reject_counts)
            if generation_attempts:
                # A pool with no duplicate reports 0 rather than leaving a gap
                # that reads the same as never recorded. Not before final
                # generation, where there is no pool to report on.
                reject_counts.setdefault("generation/duplicate", 0)
            for key, count in sorted(reject_counts.items()):
                phase, _, reason = key.partition("/")
                denominator = (
                    generated_total if phase == "train" else generation_attempts
                )
                metrics[f"sampler/s3gfn/{phase}/reject/{reason}"] = count
                metrics[f"sampler/s3gfn/{phase}/reject_rate/{reason}"] = _safe_ratio(
                    count, denominator
                )
            online_losses = _present_values(round_metrics.online_rtb_losses)
            replay_losses = _present_values(round_metrics.replay_losses)
            contrastive_losses = _present_values(round_metrics.auxiliary_losses)
            if online_losses:
                metrics["sampler/s3gfn/train/online_rtb_loss_mean"] = _mean(
                    online_losses
                )
                metrics["sampler/s3gfn/train/online_rtb_loss_final"] = online_losses[-1]
            if replay_losses:
                metrics["sampler/s3gfn/train/replay_loss_mean"] = _mean(replay_losses)
                metrics["sampler/s3gfn/train/replay_loss_final"] = replay_losses[-1]
            if contrastive_losses:
                metrics["sampler/s3gfn/train/contrastive_loss_mean"] = _mean(
                    contrastive_losses
                )
                metrics["sampler/s3gfn/train/contrastive_loss_final"] = (
                    contrastive_losses[-1]
                )
            if round_metrics.log_z_values:
                metrics["sampler/s3gfn/train/log_z_final"] = round_metrics.log_z_values[
                    -1
                ]
            if round_metrics.prior_log_ratio_means:
                # The one per-run reading of how far the policy ended from its
                # prior, so arms can be sorted by it in the runs table.
                metrics["sampler/s3gfn/train/prior_divergence_final"] = (
                    round_metrics.prior_log_ratio_means[-1]
                )
            if round_metrics.raw_reward_scores:
                metrics["sampler/s3gfn/reward/raw_mean"] = _mean(
                    round_metrics.raw_reward_scores
                )
                metrics["sampler/s3gfn/reward/raw_max"] = max(
                    round_metrics.raw_reward_scores
                )
            if round_metrics.training_duration_s is not None:
                metrics["sampler/s3gfn/train/duration_s"] = float(
                    round_metrics.training_duration_s
                )
            if round_metrics.generation_duration_s is not None:
                metrics["sampler/s3gfn/generation/duration_s"] = float(
                    round_metrics.generation_duration_s
                )
            # One scalar per series that otherwise exists only as a per-round
            # figure. Across a multi-round run a figure is an image per round,
            # which cannot be read as a trend; these make the same series
            # sortable and plottable round over round. The median over the
            # round's steps, matching the binning the figures already use: these
            # series have heavy tails, and one collapsed batch should not move
            # the round's reading.
            if round_metrics.unique_counts:
                unique_total = sum(round_metrics.unique_counts)
                metrics["sampler/s3gfn/train/unique_total"] = unique_total
                # Over the generated count, not the valid one, so this matches
                # the batch-health figure's third line and stays comparable with
                # validity_rate and synthesizable_rate. Uniqueness is the only
                # one of the three that reveals mode collapse while validity
                # stays high.
                metrics["sampler/s3gfn/train/unique_rate"] = _safe_ratio(
                    unique_total, generated_total
                )
            if round_metrics.acq_medians:
                metrics["sampler/s3gfn/acq/median"] = _median(round_metrics.acq_medians)
            if round_metrics.reward_ratio_medians:
                metrics["sampler/s3gfn/reward/concentration_median"] = _median(
                    round_metrics.reward_ratio_medians
                )
            if round_metrics.reward_effective_supports:
                metrics["sampler/s3gfn/reward/effective_support_median"] = _median(
                    round_metrics.reward_effective_supports
                )
            if round_metrics.pool_target is not None and final_candidate_count:
                # 1 when the attempt cap cut the pool short and the round went on
                # with what it had; the series to watch for a collapsing policy.
                metrics["sampler/s3gfn/generation/partial_pool"] = int(
                    final_candidate_count < round_metrics.pool_target
                )
            if round_metrics.reward_calibration is not None:
                for name, value in round_metrics.reward_calibration.items():
                    metrics[f"sampler/s3gfn/reward/calibration/{name}"] = value
            if round_metrics.above_floor_fractions:
                metrics["sampler/s3gfn/reward/above_floor_fraction_median"] = _median(
                    round_metrics.above_floor_fractions
                )
            if round_metrics.residual_means:
                # Both lines, because they rise for unrelated reasons: the
                # signed mean is what a correct log_z removes, the standard
                # deviation is what only the policy can.
                metrics["sampler/s3gfn/train/residual_mean_median"] = _median(
                    round_metrics.residual_means
                )
                metrics["sampler/s3gfn/train/residual_std_median"] = _median(
                    round_metrics.residual_stds
                )
            if round_metrics.online_gradient_norms:
                metrics["sampler/s3gfn/train/online_gradient_norm_median"] = _median(
                    round_metrics.online_gradient_norms
                )
            if round_metrics.replay_gradient_norms:
                metrics["sampler/s3gfn/train/replay_gradient_norm_median"] = _median(
                    round_metrics.replay_gradient_norms
                )

            figures: dict[str, Figure] = {}
            if include_figures:
                for key, figure in (
                    (
                        "sampler/s3gfn/training_losses",
                        _build_training_losses_figure(
                            round_metrics, max_points, bin_size
                        ),
                    ),
                    (
                        "sampler/s3gfn/log_z",
                        _build_log_z_figure(round_metrics, max_points, bin_size),
                    ),
                    (
                        "sampler/s3gfn/reward/trajectory",
                        _build_reward_figure(round_metrics, max_points, bin_size),
                    ),
                    (
                        "sampler/s3gfn/acq/trajectory",
                        _build_acq_figure(round_metrics, max_points, bin_size),
                    ),
                    (
                        "sampler/s3gfn/reward/concentration",
                        _build_reward_concentration_figure(
                            round_metrics, max_points, bin_size
                        ),
                    ),
                    (
                        "sampler/s3gfn/reward/effective_support",
                        _build_effective_support_figure(
                            round_metrics, max_points, bin_size
                        ),
                    ),
                    (
                        "sampler/s3gfn/train/batch_health",
                        _build_batch_health_figure(round_metrics, max_points, bin_size),
                    ),
                    (
                        "sampler/s3gfn/train/residual",
                        _build_residual_figure(round_metrics, max_points, bin_size),
                    ),
                    (
                        "sampler/s3gfn/train/prior_divergence",
                        _build_prior_divergence_figure(
                            round_metrics, max_points, bin_size
                        ),
                    ),
                    (
                        "sampler/s3gfn/reward/above_floor_fraction",
                        _build_above_floor_figure(round_metrics, max_points, bin_size),
                    ),
                    (
                        "sampler/s3gfn/train/gradient_norm",
                        _build_gradient_norm_figure(
                            round_metrics, max_points, bin_size
                        ),
                    ),
                ):
                    if figure is not None:
                        figures[key] = figure
            return metrics, figures
        finally:
            self._round_metrics = _RoundMetrics()


def _present_values(values: Sequence[float | None]) -> list[float]:
    """Return recorded numeric values while omitting unavailable updates."""
    return [float(value) for value in values if value is not None]


def _has_round_data(metrics: _RoundMetrics) -> bool:
    """Return whether an accumulator contains data from a completed round."""
    return bool(
        metrics.generated_counts
        or metrics.final_candidates
        or metrics.generation_attempts
        or metrics.training_duration_s is not None
        or metrics.generation_duration_s is not None
    )


def _mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty numeric sequence."""
    return float(sum(values) / len(values))


def _median(values: Sequence[float]) -> float:
    """Return the median of a non-empty numeric sequence.

    The median rather than the mean, because ``acq`` spans many orders of
    magnitude and its arithmetic mean is dominated by the largest element.
    """
    return float(statistics.median(values))


def _safe_ratio(numerator: int, denominator: int) -> float:
    """Return a ratio as a plain float, using zero for an empty denominator."""
    return 0.0 if denominator == 0 else float(numerator / denominator)


def _build_training_losses_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build a loss trajectory figure for the recorded training steps."""
    series = (
        ("online RTB", metrics.online_rtb_losses),
        ("replay", metrics.replay_losses),
        ("contrastive", metrics.auxiliary_losses),
    )
    if not any(value is not None for _, values in series for value in values):
        return None

    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    for label, values in series:
        points = [
            (step, float(value))
            for step, value in enumerate(values, start=1)
            if value is not None
        ]
        points = _bounded(_binned(points, bin_size), max_points)
        if points:
            axis.plot(
                [step for step, _ in points],
                [value for _, value in points],
                label=label,
            )
    axis.set_xlabel("Training step")
    axis.set_ylabel("S3-GFN training loss")
    axis.set_title("S3-GFN training losses")
    axis.legend()
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    return figure


def _build_log_z_figure(
    metrics: _RoundMetrics, max_points: int, bin_size: int = 1
) -> Figure | None:
    """Build a log-normalizer trajectory figure for the recorded steps."""
    if not metrics.log_z_values:
        return None

    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    points = _bounded(
        _binned(list(enumerate(metrics.log_z_values, start=1)), bin_size),
        max_points,
    )
    axis.plot([step for step, _ in points], [value for _, value in points])
    axis.set_xlabel("Training step")
    axis.set_ylabel("S3-GFN log Z")
    axis.set_title("Sampler S3-GFN: log Z")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    return figure


def _build_reward_figure(
    metrics: _RoundMetrics, max_points: int, bin_size: int = 1
) -> Figure | None:
    """Build the post-transform score trajectory for recorded training batches.

    This plots the score the loss multiplies by ``beta``, which under the
    ``power`` transform is ``log(acq)`` and therefore negative. It is kept
    unchanged so earlier runs still render; read
    :func:`_build_acq_figure` for progress and
    :func:`_build_reward_concentration_figure` for what the loss is asking.
    """
    if not metrics.raw_reward_means:
        return None

    steps = metrics.reward_steps
    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        ("mean", steps, metrics.raw_reward_means),
        ("max", steps, metrics.raw_reward_maxes),
    )
    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=False)
    axis.set_ylabel("post-transform score (log(acq) under power)")
    axis.set_title(
        "S3-GFN per training step: post-transform score before beta (mean / max)"
    )
    return _finish_step_figure(figure, axis, bin_size)


def _plot_step_series(
    axis: Axes,
    series: Sequence[tuple[str, Sequence[int], Sequence[float]]],
    max_points: int,
    bin_size: int = 1,
    *,
    positive_only: bool,
) -> None:
    """Plot one line per named per-step series against its own step numbers.

    Parameters
    ----------
    axis : Axes
        The matplotlib axis to draw on.
    series : Sequence[tuple[str, Sequence[int], Sequence[float]]]
        Legend label, training-step numbers and values for each line. The step
        numbers are explicit because a series recorded only on steps that
        produced valid molecules is shorter than the step count.
    max_points : int
        Maximum points to draw per line.
    positive_only : bool
        When True, non-positive values become NaN so a logarithmic axis leaves a
        gap for them instead of dropping the whole line.
    """
    for label, steps, values in series:
        points = _bounded(_binned(list(zip(steps, values)), bin_size), max_points)
        if not points:
            continue
        axis.plot(
            [step for step, _ in points],
            [
                value if not positive_only or value > 0.0 else float("nan")
                for _, value in points
            ],
            label=label,
        )


def _finish_step_figure(figure: Figure, axis: Axes, bin_size: int = 1) -> Figure:
    """Apply the shared legend, spine and layout treatment to a step figure."""
    axis.set_xlabel(
        "Training step"
        if bin_size <= 1
        else f"Training step (median over {bin_size}-step bins)"
    )
    axis.legend()
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    return figure


def _build_acq_figure(
    metrics: _RoundMetrics, max_points: int, bin_size: int = 1
) -> Figure | None:
    """Build the acq trajectory figure for the recorded training batches.

    ``acq`` is a fixed function of the molecule while the surrogate is frozen for
    the round, so unlike the post-transform score it carries no drift from the
    batch-relative floor and reads as absolute progress.
    """
    steps = metrics.acq_steps
    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        ("max", steps, metrics.acq_maxes),
        ("median", steps, metrics.acq_medians),
        ("min", steps, metrics.acq_mins),
    )
    if not any(value > 0.0 for _, _, values in series for value in values):
        return None

    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=True)
    axis.set_yscale("log")
    axis.set_ylabel("acq = GIBBON information gain (log scale)")
    axis.set_title(
        "S3-GFN per training step: acq of generated molecules (max / median / min)"
    )
    return _finish_step_figure(figure, axis, bin_size)


def _build_reward_concentration_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build the reward-concentration figure for the recorded training batches.

    Ratios to the batch mean, so the curve shows how hard the loss reweights the
    prior without the offset and floor drift that the absolute reward carries.
    """
    steps = metrics.reward_steps
    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        ("max(R) / mean(R)", steps, metrics.reward_ratio_maxes),
        ("median(R) / mean(R)", steps, metrics.reward_ratio_medians),
        ("min(R) / mean(R)", steps, metrics.reward_ratio_mins),
    )
    if not any(values for _, _, values in series):
        return None

    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=True)
    axis.axhline(1.0, color="grey", linewidth=0.8, linestyle="--", label="batch mean")
    axis.set_yscale("log")
    axis.set_ylabel("R / mean(R)")
    axis.set_title(
        "S3-GFN per training step: reward concentration, R divided by batch mean R"
    )
    return _finish_step_figure(figure, axis, bin_size)


def _build_effective_support_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build the reward effective-support figure for the training batches.

    The effective support cannot exceed the number of valid molecules the step
    scored, so that count is drawn alongside it as the ceiling.
    """
    if not metrics.reward_effective_supports:
        return None

    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        (
            "effective support",
            metrics.reward_steps,
            metrics.reward_effective_supports,
        ),
        (
            "valid molecules in batch (ceiling)",
            list(range(1, len(metrics.valid_counts) + 1)),
            [float(count) for count in metrics.valid_counts],
        ),
    )
    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=False)
    axis.set_ylim(bottom=0.0)
    axis.set_ylabel("effective support (molecules)")
    axis.set_title(
        "S3-GFN per training step: effective support of the reward "
        "(molecules out of batch)"
    )
    return _finish_step_figure(figure, axis, bin_size)


def _build_batch_health_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build the generated-batch health figure for the recorded training steps.

    Every line is a fraction of the molecules the policy was asked for, so the
    three are directly comparable. Uniqueness is the only one of them that
    reveals mode collapse while validity stays high.
    """
    generated = metrics.generated_counts
    if not generated:
        return None

    steps = list(range(1, len(generated) + 1))
    series: list[tuple[str, Sequence[int], Sequence[float]]] = [
        (
            "valid",
            steps,
            [
                _safe_ratio(count, total)
                for count, total in zip(metrics.valid_counts, generated)
            ],
        ),
        (
            "synthesizable",
            steps,
            [
                _safe_ratio(count, total)
                for count, total in zip(metrics.synthesizable_counts, generated)
            ],
        ),
    ]
    if metrics.unique_counts:
        series.append(
            (
                "unique",
                steps,
                [
                    _safe_ratio(count, total)
                    for count, total in zip(metrics.unique_counts, generated)
                ],
            )
        )

    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=False)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("fraction of generated batch")
    axis.set_title(
        "S3-GFN per training step: generated-batch health "
        "(valid / synthesizable / unique)"
    )
    return _finish_step_figure(figure, axis, bin_size)


def _build_residual_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build the RTB residual figure for the on-policy training batches.

    The loss is the mean squared residual, so it rises for two unrelated
    reasons. The signed mean is the part a correct ``log_z`` removes; the
    standard deviation is the part only the policy can remove, by matching the
    shape of the reward.
    """
    if not metrics.residual_means:
        return None

    steps = metrics.residual_steps
    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        ("mean (log_z off its level)", steps, metrics.residual_means),
        ("standard deviation (reward shape unmatched)", steps, metrics.residual_stds),
    )
    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=False)
    axis.axhline(0.0, color="grey", linewidth=0.8, linestyle="--", label="zero")
    axis.set_ylabel("RTB residual (nats)")
    axis.set_title(
        "S3-GFN per training step: on-policy RTB residual (mean / standard deviation)"
    )
    return _finish_step_figure(figure, axis, bin_size)


def write_reject_log(
    metrics: _RoundMetrics,
    path: str,
    *,
    round_index: int,
) -> str | None:
    """Write the round's retained rejects to a CSV.

    Parameters
    ----------
    metrics : _RoundMetrics
        Accumulator holding the reservoir sample.
    path : str
        Destination path. ``{round}`` is replaced by the zero-padded round
        index, so successive rounds do not overwrite one another.
    round_index : int
        Round the rejects came from.

    Returns
    -------
    str or None
        The path written, or None when there was nothing to write.
    """
    if not metrics.reject_examples:
        return None
    resolved = Path(path.replace("{round}", f"{round_index:04d}"))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("phase", "reason", "smiles", "length"))
        for phase, reason, smiles in metrics.reject_examples:
            writer.writerow((phase, reason, smiles, len(smiles)))
    _logger.info(
        "Wrote %d sampled reject(s) to %s.",
        len(metrics.reject_examples),
        resolved,
    )
    return str(resolved)


def write_generation_summary(
    metrics: _RoundMetrics,
    path: str,
    *,
    round_index: int,
    n_samples: int,
    max_attempts: int,
    generation_elapsed_s: float | None = None,
) -> str | None:
    """Write the round's training and generation counts to a JSON file.

    These are the numbers the W&B summary carries as ``sampler/s3gfn/generation/*``
    and ``sampler/s3gfn/train/*``, and they are the ones that decide whether an arm
    is healthy: the generation yield, the attempts it took, and why strings were
    thrown away. A round that cannot reach ``n_samples`` raises before the round's
    metrics are ever flushed, so ``round_history.jsonl`` is empty for exactly the
    arms that collapsed. Writing this from the accumulator, which survives the
    failure, is what keeps those arms' numbers on disk.

    Parameters
    ----------
    metrics : _RoundMetrics
        Accumulator for the round.
    path : str
        Destination path. ``{round}`` is replaced by the zero-padded round index.
    round_index : int
        Round the counts came from.
    n_samples : int
        Number of unique candidates the round was asked for.
    max_attempts : int
        The generation attempt cap in force.
    generation_elapsed_s : float, optional
        Seconds spent in final generation. Passed in rather than read from
        ``metrics.generation_duration_s``, which is only set after a round
        succeeds.

    Returns
    -------
    str or None
        The path written, or None when the round recorded nothing.

    Notes
    -----
    On a successful round ``accepted_count`` is the size of the final pool. On a
    failed one no pool exists, so it is the unique valid molecules the loop had
    accumulated, ``attempts - invalid - duplicates``; that identity is exact only
    because nothing is capped away before the target is reached.
    """
    attempts = metrics.generation_attempts
    generated_total = sum(metrics.generated_counts)
    if attempts == 0 and generated_total == 0:
        return None
    reached_target = len(metrics.final_candidates) == n_samples
    if metrics.final_candidates:
        accepted = len(metrics.final_candidates)
    else:
        accepted = max(
            attempts - metrics.generation_invalid - metrics.generation_duplicates,
            0,
        )
    valid_total = sum(metrics.valid_counts)
    synthesizable_total = sum(metrics.synthesizable_counts)
    unique_total = sum(metrics.unique_counts) if metrics.unique_counts else None

    reject_counts: dict[str, dict[str, int]] = {"train": {}, "generation": {}}
    reject_rates: dict[str, dict[str, float]] = {"train": {}, "generation": {}}
    for key, count in sorted(metrics.reject_counts.items()):
        phase, _, reason = key.partition("/")
        denominator = generated_total if phase == "train" else attempts
        reject_counts.setdefault(phase, {})[reason] = count
        reject_rates.setdefault(phase, {})[reason] = _safe_ratio(count, denominator)

    summary = {
        "round": round_index,
        "reached_target": reached_target,
        "n_samples_requested": n_samples,
        "generation": {
            "max_attempts": max_attempts,
            "attempts": attempts,
            "cap_reached": attempts >= max_attempts,
            "accepted_count": accepted,
            "yield": _safe_ratio(accepted, attempts),
            "invalid": metrics.generation_invalid,
            "invalid_rate": _safe_ratio(metrics.generation_invalid, attempts),
            "duplicates": metrics.generation_duplicates,
            "duplicate_rate": _safe_ratio(metrics.generation_duplicates, attempts),
            "reject_counts": reject_counts["generation"],
            "reject_rates": reject_rates["generation"],
            "duration_s": generation_elapsed_s,
        },
        "train": {
            "online_updates": metrics.online_updates,
            "replay_updates": metrics.replay_updates,
            "generated_total": generated_total,
            "valid_total": valid_total,
            "synthesizable_total": synthesizable_total,
            "unique_total": unique_total,
            "validity_rate": _safe_ratio(valid_total, generated_total),
            "synthesizable_rate": _safe_ratio(synthesizable_total, valid_total),
            "unique_rate": (
                None
                if unique_total is None
                else _safe_ratio(unique_total, generated_total)
            ),
            "reject_counts": reject_counts["train"],
            "reject_rates": reject_rates["train"],
            "positive_buffer": metrics.positive_buffer_size,
            "negative_buffer": metrics.negative_buffer_size,
            "duration_s": metrics.training_duration_s,
        },
    }
    # A round that hit the cap but met min_pool_size carries its pool forward:
    # reached_target is False, yet a pool exists.
    summary["partial_pool"] = bool(metrics.final_candidates) and not reached_target
    if metrics.reward_calibration is not None:
        summary["reward_calibration"] = dict(metrics.reward_calibration)
    resolved = Path(path.replace("{round}", f"{round_index:04d}"))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _logger.info("Wrote the generation summary to %s.", resolved)
    return str(resolved)


def write_pool_log(
    candidates: Sequence[Candidate],
    path: str,
    *,
    round_index: int,
) -> str | None:
    """Write the generated candidate pool to a CSV.

    The column is named ``SMILES`` so the file drops straight into the
    evaluation pipeline that scores the prior's molecules, letting the same
    restored surrogate and the same acquisition rank both pools.

    Parameters
    ----------
    candidates : Sequence of Candidate
        The pool the round generated.
    path : str
        Destination path, with ``{round}`` replaced by the zero-padded round
        index.
    round_index : int
        Round the pool came from.

    Returns
    -------
    str or None
        The path written, or None when the pool was empty.
    """
    if not candidates:
        return None
    resolved = Path(path.replace("{round}", f"{round_index:04d}"))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("SMILES", "fidelity"))
        for candidate in candidates:
            writer.writerow(
                (
                    candidate.x,
                    "" if candidate.fidelity is None else candidate.fidelity,
                )
            )
    _logger.info(
        "Wrote the %d-molecule generated pool to %s.",
        len(candidates),
        resolved,
    )
    return str(resolved)


def _build_prior_divergence_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build the policy-versus-prior divergence figure for the training batches.

    The mean of ``log p_policy - log p_prior`` over molecules the policy itself
    sampled estimates ``KL(policy || prior)``. It is taken over the molecules
    that reached the loss -- valid and synthesizable -- so it understates the
    divergence of a policy that has started producing invalid strings.
    """
    if not metrics.prior_log_ratio_means:
        return None

    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        (
            "mean log p_policy - log p_prior",
            metrics.residual_steps,
            metrics.prior_log_ratio_means,
        ),
    )
    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=False)
    axis.axhline(0.0, color="grey", linewidth=0.8, linestyle="--", label="at the prior")
    axis.set_ylabel("estimated KL(policy || prior) (nats)")
    axis.set_title(
        "S3-GFN per training step: how far the policy has moved from its prior"
    )
    return _finish_step_figure(figure, axis, bin_size)


def _build_above_floor_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build the above-floor fraction figure for the recorded training batches.

    Under a fixed log-score floor every molecule below it earns the same reward,
    so the reward is close to two-level and progress is the policy generating
    more molecules above the floor. The batch median cannot show that while it
    sits below the floor.
    """
    if not metrics.above_floor_fractions:
        return None

    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        (
            "above the log-score floor",
            metrics.above_floor_steps,
            metrics.above_floor_fractions,
        ),
    )
    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=False)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("fraction of valid molecules in batch")
    axis.set_title(
        "S3-GFN per training step: molecules scoring above the log-score floor"
    )
    return _finish_step_figure(figure, axis, bin_size)


def _build_gradient_norm_figure(
    metrics: _RoundMetrics,
    max_points: int,
    bin_size: int = 1,
) -> Figure | None:
    """Build the pre-clipping gradient-norm figure for the training updates.

    Where a line sits above the clipping threshold, the clip and not the
    learning rate set the size of that update.
    """
    series: tuple[tuple[str, Sequence[int], Sequence[float]], ...] = (
        (
            "on-policy update",
            metrics.online_gradient_norm_steps,
            metrics.online_gradient_norms,
        ),
        (
            "replay update",
            metrics.replay_gradient_norm_steps,
            metrics.replay_gradient_norms,
        ),
    )
    if not any(value > 0.0 for _, _, values in series for value in values):
        return None

    figure = Figure(figsize=(8.0, 4.5))
    axis = figure.add_subplot(1, 1, 1)
    _plot_step_series(axis, series, max_points, bin_size, positive_only=True)
    if metrics.gradient_clip_norm is not None:
        axis.axhline(
            metrics.gradient_clip_norm,
            color="grey",
            linewidth=0.8,
            linestyle="--",
            label="clipping threshold",
        )
    axis.set_yscale("log")
    axis.set_ylabel("global gradient norm before clipping")
    axis.set_title("S3-GFN per training step: gradient norm before clipping")
    return _finish_step_figure(figure, axis, bin_size)


#: Fewest points a binned curve should keep.
_MIN_BINNED_POINTS = 50


def _effective_bin_size(n_steps: int, bin_size: int) -> int:
    """Shrink the binning window so a short round still draws a curve.

    A 300-step round binned at 100 would be three points. The window is
    capped at what keeps ``_MIN_BINNED_POINTS`` of them, so only a round of
    at least ``_MIN_BINNED_POINTS * bin_size`` steps uses the full window.

    It is resolved once per round, from the step count, so every series on
    every figure shares one window. Deriving it per series from that series
    own extent would leave one figure holding lines binned differently.

    Parameters
    ----------
    n_steps : int
        Training steps the round ran.
    bin_size : int
        Requested window.

    Returns
    -------
    int
        The window to use, at least 1.
    """
    if bin_size <= 1:
        return 1
    return min(bin_size, max(1, n_steps // _MIN_BINNED_POINTS))


def _binned(
    values: Sequence[tuple[int, float]], bin_size: int
) -> list[tuple[int, float]]:
    """Reduce a per-step series to one median per window of training steps.

    One point per training step is unreadable over thousands of steps: the
    batch-to-batch spread swamps the trend. Thinning the line instead, as
    :func:`_bounded` does alone, drops points but keeps every surviving one as
    noisy as it was.

    The window median rather than its mean, because these series are
    heavy-tailed -- one batch that happens to contain a high-information
    molecule moves a mean far more than it moves the level the curve is meant
    to show. The median reports the typical batch and ignores the spike. Where
    the spikes themselves matter, the figures already carry a separate max
    line, which is reduced the same way and so becomes the typical max.

    Windows are taken over the *step number*, not over position in the list, so
    series recorded only on steps that produced valid molecules stay aligned
    with the ones recorded every step.

    Parameters
    ----------
    values : Sequence[tuple[int, float]]
        ``(step, value)`` pairs, in step order.
    bin_size : int
        Steps per window. One or less returns the input unchanged.

    Returns
    -------
    list[tuple[int, float]]
        One pair per non-empty window: its median step and the median of its
        finite values, or NaN where a window holds none, so the line breaks
        instead of implying data that was never recorded.
    """
    if bin_size <= 1 or not values:
        return list(values)
    totals: dict[int, list[float]] = {}
    steps: dict[int, list[int]] = {}
    for step, value in values:
        key = step // bin_size
        steps.setdefault(key, []).append(step)
        if math.isfinite(value):
            totals.setdefault(key, []).append(value)
    binned: list[tuple[int, float]] = []
    for key in sorted(steps):
        window = totals.get(key, ())
        binned.append(
            (
                round(statistics.median(steps[key])),
                statistics.median(window) if window else float("nan"),
            )
        )
    return binned


def _bounded(
    values: Sequence[tuple[int, float]], max_points: int
) -> list[tuple[int, float]]:
    """Return a deterministic evenly-spaced plot subset."""
    if len(values) <= max_points:
        return list(values)
    if max_points == 1:
        return [values[0]]
    indices = [
        index * (len(values) - 1) // (max_points - 1) for index in range(max_points)
    ]
    return [values[index] for index in indices]


def write_training_samples_log(
    metrics: _RoundMetrics,
    path: str,
    *,
    round_index: int,
) -> str | None:
    """Write every molecule the policy generated while training, gzipped.

    The 100k pool in ``generated_pool_round_*.csv`` is a single snapshot taken
    AFTER a round's training, from that round's final policy. This is what the
    policy explored WHILE learning -- and since the policy is never
    checkpointed, nothing can reproduce it after the run ends.

    Gzipped because it is 320,000 rows a round at 5,000 steps and a batch of
    64: ~21.5 MB plain against ~6 MB compressed, and ``pandas.read_csv`` reads
    ``.csv.gz`` with no change at the call site. Written once at the end of the
    round rather than per step, which is one write to a networked filesystem
    instead of five thousand.

    Columns
    -------
    ``step``
        Training step that generated the molecule, 1-based.
    ``smiles``
        The molecule, as the sampler canonicalized it.
    ``log_gibbon``
        When the sampler recorded log scores (the ``power`` reward), the
        unclipped log acquisition, named after ``log_score_column``. It is not
        clipped at ``log_score_floor`` or multiplied by beta; the loss used
        ``max(log_gibbon, log_score_floor)``. These two columns are then absent.
    ``reward_input_score``
        Otherwise, the post-transform score the loss multiplied by beta.
    ``acquisition_score``
        Otherwise, the raw acquisition value, or empty where the step reported
        none.

    Parameters
    ----------
    metrics : _RoundMetrics
        Accumulator holding the round's per-molecule records.
    path : str
        Destination path, with ``{round}`` replaced by the zero-padded round
        index. ``.gz`` is appended when absent, so the name never claims to be
        plain CSV.
    round_index : int
        Round the molecules came from.

    Returns
    -------
    str or None
        The path written, or None when the round recorded none.
    """
    if not metrics.training_sample_smiles:
        return None
    resolved = Path(path.replace("{round}", f"{round_index:04d}"))
    if resolved.suffix != ".gz":
        resolved = resolved.with_name(resolved.name + ".gz")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if metrics.training_sample_log_scores:
        header = (metrics.log_score_column,)
        scores = [metrics.training_sample_log_scores]
    else:
        header = ("reward_input_score", "acquisition_score")
        scores = [
            metrics.training_sample_rewards,
            [
                "" if math.isnan(value) else value
                for value in metrics.training_sample_acqs
            ],
        ]
    with gzip.open(resolved, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "smiles", *header))
        writer.writerows(
            zip(
                metrics.training_sample_steps,
                metrics.training_sample_smiles,
                *scores,
                strict=True,
            )
        )
    _logger.info(
        "Wrote %d training molecule(s) to %s.",
        len(metrics.training_sample_smiles),
        resolved,
    )
    return str(resolved)


#: Per-step series written by :func:`write_training_steps_log`, as
#: ``(column, series attribute, step-index attribute)``. A ``None`` step index
#: means the series is appended on EVERY step, so its position is the step.
#: The others are recorded conditionally and carry their own step numbers --
#: without them a step that yielded nothing would shift every later point one
#: to the left, worst exactly when validity is collapsing.
_TRAINING_STEP_SERIES: tuple[tuple[str, str, str | None], ...] = (
    ("generated", "generated_counts", None),
    ("valid", "valid_counts", None),
    ("synthesizable", "synthesizable_counts", None),
    ("unique", "unique_counts", None),
    ("desalted", "desalted_counts", None),
    ("online_loss", "online_rtb_losses", None),
    ("replay_loss", "replay_losses", None),
    ("auxiliary_loss", "auxiliary_losses", None),
    ("log_z", "log_z_values", None),
    ("step_duration_s", "training_step_durations_s", None),
    ("reward_mean", "raw_reward_means", "reward_steps"),
    ("reward_max", "raw_reward_maxes", "reward_steps"),
    ("reward_min", "raw_reward_mins", "reward_steps"),
    ("reward_median", "raw_reward_medians", "reward_steps"),
    ("{log}_mean", "log_score_means", "reward_steps"),
    ("{log}_max", "log_score_maxes", "reward_steps"),
    ("{log}_min", "log_score_mins", "reward_steps"),
    ("{log}_median", "log_score_medians", "reward_steps"),
    ("reward_ratio_max", "reward_ratio_maxes", "reward_steps"),
    ("reward_ratio_median", "reward_ratio_medians", "reward_steps"),
    ("reward_ratio_min", "reward_ratio_mins", "reward_steps"),
    ("reward_effective_support", "reward_effective_supports", "reward_steps"),
    ("acq_max", "acq_maxes", "acq_steps"),
    ("acq_median", "acq_medians", "acq_steps"),
    ("acq_min", "acq_mins", "acq_steps"),
    ("above_floor_fraction", "above_floor_fractions", "above_floor_steps"),
    ("residual_mean", "residual_means", "residual_steps"),
    ("residual_std", "residual_stds", "residual_steps"),
    ("prior_log_ratio_mean", "prior_log_ratio_means", "residual_steps"),
    ("online_gradient_norm", "online_gradient_norms", "online_gradient_norm_steps"),
    ("replay_gradient_norm", "replay_gradient_norms", "replay_gradient_norm_steps"),
)

#: Series the step file leaves out when it has the unclipped log scores: the
#: clipped reward and the raw acquisition summaries. They stay in memory, since
#: the figures and round metrics are drawn from them.
_REPLACED_BY_LOG_SCORES = frozenset(
    {
        "raw_reward_means",
        "raw_reward_maxes",
        "raw_reward_mins",
        "raw_reward_medians",
        "acq_maxes",
        "acq_medians",
        "acq_mins",
    }
)


def write_training_steps_log(
    metrics: _RoundMetrics,
    path: str,
    *,
    round_index: int,
    log_level: int = logging.INFO,
) -> str | None:
    """Write the round's per-step training series as one CSV.

    The same numbers the eleven per-step figures are drawn from. Those figures
    are PNGs: without this file a round's within-round dynamics could be looked
    at but not re-binned, overlaid across rounds, or computed on -- and the
    policy is not checkpointed, so they could not be regenerated either.

    One row per training step, 1-based, with an empty cell where a series did
    not record that step. Conditionally recorded series are placed by their own
    step numbers rather than by position, so a step that produced no valid
    molecules leaves a gap instead of shifting the rest of the curve.

    About 5,000 rows a round -- a megabyte or two, so this one is left
    uncompressed and stays greppable.

    When the round recorded log scores (the ``power`` reward), the
    ``{log_score_column}_mean/max/min/median`` columns summarise each batch's
    unclipped log acquisition, and replace the ``reward_*`` summaries of the
    clipped reward and the ``acq_*`` summaries of the raw acquisition.

    The sampler also calls this during training. The file is replaced
    atomically, so a job killed mid-write keeps the previous complete one.

    Parameters
    ----------
    metrics : _RoundMetrics
        Accumulator holding the round's series.
    path : str
        Destination path, with ``{round}`` replaced by the zero-padded round
        index.
    round_index : int
        Round the series came from.
    log_level : int, optional
        Level of the "wrote" log line.

    Returns
    -------
    str or None
        The path written, or None when the round recorded no steps.
    """
    total_steps = len(metrics.generated_counts)
    if total_steps < 1:
        return None
    columns: list[str] = []
    by_step: list[dict[int, Any]] = []
    for column, series_attr, step_attr in _TRAINING_STEP_SERIES:
        series = getattr(metrics, series_attr, None)
        if not series or (
            metrics.log_score_medians and series_attr in _REPLACED_BY_LOG_SCORES
        ):
            continue
        if step_attr is None:
            placed = {index + 1: value for index, value in enumerate(series)}
        else:
            steps = getattr(metrics, step_attr, None) or []
            placed = dict(zip(steps, series))
        columns.append(column.format(log=metrics.log_score_column))
        by_step.append(placed)

    resolved = Path(path.replace("{round}", f"{round_index:04d}"))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f".{resolved.name}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("step", *columns))
            for step in range(1, total_steps + 1):
                writer.writerow(
                    (
                        step,
                        *(
                            "" if (value := placed.get(step)) is None else value
                            for placed in by_step
                        ),
                    )
                )
        os.replace(temporary, resolved)
    finally:
        temporary.unlink(missing_ok=True)
    _logger.log(
        log_level,
        "Wrote %d training step(s) across %d series to %s.",
        total_steps,
        len(columns),
        resolved,
    )
    return str(resolved)


def write_prior_score_log(
    smiles: Sequence[str],
    log_scores: Sequence[float],
    path: str,
    *,
    round_index: int,
    column: str,
) -> str:
    """Write the prior sample's log scores for one round, gzipped.

    The distribution the round's ``beta`` and log-score floor were derived
    from. It cannot be recomputed after the run, because the acquisition's
    sampled max values are not saved.

    Parameters
    ----------
    smiles : Sequence[str]
        The prior molecules, in the order they were scored.
    log_scores : Sequence[float]
        Their unclipped log acquisition, in the same order.
    path : str
        Destination path, with ``{round}`` replaced by the zero-padded round
        index.
    round_index : int
        Round the scores belong to.
    column : str
        Name of the score column, ``"log_gibbon"`` under GIBBON.

    Returns
    -------
    str
        The path written.
    """
    resolved = Path(path.replace("{round}", f"{round_index:04d}"))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f".{resolved.name}.tmp")
    try:
        with gzip.open(temporary, "wt", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("smiles", column))
            writer.writerows(zip(smiles, log_scores, strict=True))
        os.replace(temporary, resolved)
    finally:
        temporary.unlink(missing_ok=True)
    _logger.info("Wrote %d prior score(s) to %s.", len(log_scores), resolved)
    return str(resolved)
