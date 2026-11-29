"""What a built S3-GFN lifecycle computes with, read from its objects.

The sampler's config names only what it lets a user set. Everything else that
shapes the policy -- the checkpoint revision, the library's generation and
optimizer defaults, the constants of the replay buffers -- is read here from the
objects themselves, so the run record cannot drift from what ran. Values that
change from round to round (beta, the floor, seeds) are not settings and are
logged as round metrics.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from activelearning.sampler import reward_calibration
from activelearning.sampler.reward_transform import MAX_LOG_SCORE_SPREAD
from activelearning.sampler.s3gfn import replay_buffer

#: Files of a local checkpoint directory that identify it.
_CHECKPOINT_SUFFIXES = (".safetensors", ".bin", ".pt", ".json", ".py", ".model")


def describe_lifecycle(
    sampler: Any,
    *,
    model: Any,
    optimizer: torch.optim.Optimizer | None = None,
    positive_buffer: Any | None = None,
    negative_buffer: Any | None = None,
    synthesizability: Any | None = None,
    positive_sampling: Mapping[str, Any] | None = None,
    negative_sampling: Mapping[str, Any] | None = None,
    canonical_smiles_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the settings of one built policy, and of its training if any.

    Parameters
    ----------
    sampler : S3GFNSampler
        The sampler the objects belong to.
    model : S3GFNModel
        This lifecycle's policy, prior and tokenizer.
    optimizer : torch.optim.Optimizer, optional
        The training optimizer, with any scheduler already attached. ``None``
        for a lifecycle that does not train, which leaves out the training
        sections.
    positive_buffer, negative_buffer : ReplayBuffer, optional
        The replay buffers training fills.
    synthesizability : SAScoreSynthesizability, optional
        The filter that decides which trajectories train as positives.
    positive_sampling, negative_sampling : Mapping, optional
        The arguments each replay minibatch is drawn with.
    canonical_smiles_options : Mapping, optional
        The RDKit options generated molecules are rewritten with.
    """
    settings: dict[str, Any] = {
        "policy": _module_record(model.policy),
        "prior": _module_record(model.prior),
        "model_config": _public_dict(getattr(model.policy, "config", None)),
        "pretrained": _pretrained_record(
            sampler.model_name_or_path,
            getattr(getattr(model.policy, "config", None), "_commit_hash", None),
            sampler.cache_dir,
            filename="config.json",
        ),
        "tokenizer": _tokenizer_record(sampler, model),
        "generation": generation_record(
            model,
            max_length=sampler.max_length,
            temperature=sampler.sampling_temperature,
        ),
        "final_generation": {
            "batch_size": sampler.effective_generation_batch_size,
            "max_attempts": sampler.max_generation_attempts,
        },
        "canonical_smiles": dict(canonical_smiles_options or {}),
        "loss": getattr(model, "loss", None),
    }
    if model.fidelity_head is not None:
        settings["fidelity_head"] = _module_record(model.fidelity_head)
    if optimizer is None:
        return settings

    settings["optimizer"] = _optimizer_record(optimizer)
    settings["lr_schedule"] = (
        None
        if sampler.num_warmup_steps == 0
        else {
            "shape": "linear warmup, then linear decay to zero",
            "num_warmup_steps": sampler.num_warmup_steps,
            "num_training_steps": sampler.n_train_steps,
        }
    )
    settings["gradient_clipping"] = {
        "max_norm": sampler.gradient_clip_norm,
        "norm_type": inspect.signature(torch.nn.utils.clip_grad_norm_)
        .parameters["norm_type"]
        .default,
    }
    settings["positive_replay"] = _buffer_record(positive_buffer, positive_sampling)
    settings["negative_replay"] = _buffer_record(negative_buffer, negative_sampling)
    if synthesizability is not None:
        settings["synthesizability"] = {
            "class": _qualified_name(type(synthesizability)),
            "threshold": synthesizability.threshold,
            "invalid_score": synthesizability.invalid_score,
            "cache_size": synthesizability.cache_size,
        }
    if sampler.reward_calibration is not None:
        settings["reward_calibration"] = {
            "lower_reference_percentile": (
                reward_calibration.LOWER_REFERENCE_PERCENTILE
            ),
            "upper_reference_percentile": (
                reward_calibration.UPPER_REFERENCE_PERCENTILE
            ),
            "min_prior_scores": reward_calibration.MIN_SCORES,
        }
    elif sampler.reward_transform == "power" and sampler.log_score_floor is None:
        settings["reward_floor_below_batch_max_nats"] = MAX_LOG_SCORE_SPREAD
    return settings


def generation_record(
    model: Any, *, max_length: int, temperature: float
) -> dict[str, Any] | None:
    """Return the generation config the policy samples under, defaults included.

    This repeats the merge ``transformers`` does at the start of ``generate``:
    the policy's generation config, rebuilt from the model config if it was
    never modified, updated with the arguments the sampler passes.

    Returns
    -------
    dict or None
        Every generation setting, and ``logits_warpers`` naming the filters
        applied to the next-token distribution; ``None`` for a policy with no
        generation config.
    """
    policy = model.policy
    generation_config = getattr(policy, "generation_config", None)
    if generation_config is None:
        return None
    if getattr(generation_config, "_from_model_config", False) and (
        generation_config._original_object_hash == hash(generation_config)
    ):
        rebuilt = type(generation_config).from_model_config(policy.config)
        if rebuilt != generation_config:
            generation_config = rebuilt
    generation_config = copy.deepcopy(generation_config)
    arguments = model.sampling_arguments(
        count=1, max_length=max_length, temperature=temperature
    )
    generation_config.update(**arguments)
    record = _public_dict(generation_config)
    assert record is not None
    # The batch being sampled, which differs between training and generation.
    record.pop("num_return_sequences", None)
    warpers = getattr(policy, "_get_logits_warper", None)
    if callable(warpers):
        # A private method: losing it to a library change must not lose the rest.
        try:
            record["logits_warpers"] = [
                type(warper).__name__ for warper in warpers(generation_config)
            ]
        except (AttributeError, TypeError, ValueError) as error:
            record["logits_warpers"] = f"could not be listed: {error}"
    return record


def _qualified_name(cls: type) -> str:
    """Return a class's module and name.

    For checkpoint code that ``transformers`` downloads, the module path holds
    the commit of the code.
    """
    return f"{cls.__module__}.{cls.__qualname__}"


def _public_dict(config: Any) -> dict[str, Any] | None:
    """Return a ``transformers`` config as a dict without its private keys."""
    to_dict = getattr(config, "to_dict", None)
    if not callable(to_dict):
        return None
    return {key: value for key, value in to_dict().items() if not key.startswith("_")}


def _module_record(module: torch.nn.Module) -> dict[str, Any]:
    """Return a module's class, size and parameter dtypes."""
    parameters = list(module.parameters())
    return {
        "class": _qualified_name(type(module)),
        "num_parameters": sum(parameter.numel() for parameter in parameters),
        "dtypes": sorted({str(parameter.dtype) for parameter in parameters}),
    }


def _pretrained_record(
    name_or_path: str,
    commit_hash: str | None,
    cache_dir: str | None,
    *,
    filename: str,
) -> dict[str, Any]:
    """Return which version of a checkpoint or tokenizer was loaded.

    A Hugging Face name alone does not say: the repository behind it can change.
    A local directory has no revision, so its files are hashed instead.
    """
    record: dict[str, Any] = {
        "name_or_path": name_or_path,
        "revision": commit_hash
        or _cached_revision(name_or_path, cache_dir, filename),
    }
    if Path(name_or_path).is_dir():
        record["files_sha256"] = dict(_directory_sha256(str(name_or_path)))
    return record


def _cached_revision(name: str, cache_dir: str | None, filename: str) -> str | None:
    """Return the commit of the cached copy of ``filename``, if there is one."""
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(name, filename, cache_dir=cache_dir)
    except (ImportError, OSError, ValueError):
        return None
    if not isinstance(path, str):
        return None
    parts = Path(path).parts
    if "snapshots" not in parts:
        return None
    return parts[parts.index("snapshots") + 1]


@lru_cache(maxsize=4)
def _directory_sha256(directory: str) -> tuple[tuple[str, str], ...]:
    """Return the SHA-256 of each checkpoint file in ``directory``."""
    digests = []
    for path in sorted(Path(directory).iterdir()):
        if not path.is_file() or path.suffix not in _CHECKPOINT_SUFFIXES:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        digests.append((path.name, digest.hexdigest()))
    return tuple(digests)


def _tokenizer_record(sampler: Any, model: Any) -> dict[str, Any]:
    """Return the tokenizer's version, size and special tokens."""
    tokenizer = model.tokenizer
    init_kwargs = getattr(tokenizer, "init_kwargs", None) or {}
    record = _pretrained_record(
        sampler.tokenizer_name_or_path,
        init_kwargs.get("_commit_hash"),
        sampler.cache_dir,
        filename="tokenizer_config.json",
    )
    record["class"] = _qualified_name(type(tokenizer))
    record["vocab_size"] = (
        len(tokenizer) if hasattr(tokenizer, "__len__") else None
    )
    record["pad_token_id"] = model.pad_token_id
    record["eos_token_id"] = model.eos_token_id
    return record


def _optimizer_record(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Return every hyperparameter of every parameter group."""
    groups = []
    for group in optimizer.param_groups:
        settings = {
            key: value
            for key, value in group.items()
            if key not in ("params", "initial_lr")
        }
        # A scheduler moves `lr` from the start; `initial_lr` is the set value.
        if "initial_lr" in group:
            settings["lr"] = group["initial_lr"]
        settings["num_parameters"] = sum(p.numel() for p in group["params"])
        groups.append(settings)
    return {"class": _qualified_name(type(optimizer)), "param_groups": groups}


def _buffer_record(
    buffer: Any | None, sampling: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """Return one replay buffer's settings, or ``None`` if there is none."""
    if buffer is None:
        return None
    record: dict[str, Any] = {
        "capacity": buffer.capacity,
        "retention_policy": buffer.policy,
        "sampling_arguments": dict(sampling or {}),
    }
    if buffer.policy == "reward":
        record["similarity_threshold"] = buffer.similarity_threshold
        record["fingerprint"] = {
            "type": "Morgan",
            "radius": replay_buffer.FINGERPRINT_RADIUS,
            "bits": replay_buffer.FINGERPRINT_BITS,
        }
    if sampling and sampling.get("reward_prioritized"):
        record["priority_epsilon"] = replay_buffer.PRIORITY_EPSILON
    return record
