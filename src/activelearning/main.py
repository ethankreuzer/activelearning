"""Entry point for the active learning loop.

Usage
-----
    uv run activelearning <config.yaml> [<config2.yaml> ...] [key=value ...]

Positional arguments
--------------------
args
    One or more YAML configuration file paths, optionally followed by
    OmegaConf dotlist overrides. Arguments containing ``=`` are treated as
    overrides; all other arguments are treated as config file paths.
    Multiple config files are merged left to right (later files take
    precedence for shared keys). Overrides are applied last.

Examples
--------
    # Single config with overrides
    uv run activelearning config/base.yaml budget.available_budget=10

    # Merge two configs, then apply an override
    uv run activelearning config/base.yaml config/mf.yaml sampler.num_samples=500
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig, OmegaConf

from activelearning.logger.config import bootstrap_logger_backend_imports
from activelearning.utils.config_loader import load_config

if TYPE_CHECKING:
    from activelearning.config import ActiveLearningConfig


#: Environment variable overriding how much of the library's own logging is
#: shown, by name (``DEBUG``, ``INFO``, ``WARNING``, ...).
_LOG_LEVEL_VARIABLE = "ACTIVELEARNING_LOG_LEVEL"

#: Marks the handler this module installed, so configuring twice is harmless.
_HANDLER_NAME = "activelearning-stdout"

_module_logger = logging.getLogger(__name__)


def configure_logging(level: int | str | None = None) -> None:
    """Send this library's logging to stdout, third-party logging to warnings.

    Nothing configured the ``logging`` module before this, so the root logger
    had no handler and Python's last-resort fallback applied: WARNING and above,
    to stderr, and every ``logger.info`` in the library discarded. That is why
    job 24882282 docked 2,000 molecules without printing one progress line.

    Only the ``activelearning`` logger is lowered to INFO. Doing it at the root
    would turn on every dependency's INFO logging -- botorch, matplotlib, wandb
    and graphium among them -- and bury the run's own output.

    Records go to **stdout** so a job's log is in one file, the one not already
    full of RDKit's parse complaints, which it writes to stderr from C++ and
    which no Python logging setting affects.

    Parameters
    ----------
    level : int or str, optional
        Level for the ``activelearning`` logger. Defaults to the
        ``ACTIVELEARNING_LOG_LEVEL`` environment variable, else INFO.
    """
    if level is None:
        level = os.environ.get(_LOG_LEVEL_VARIABLE) or logging.INFO
    root = logging.getLogger()
    if not any(handler.name == _HANDLER_NAME for handler in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.name = _HANDLER_NAME
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root.addHandler(handler)
    # The root stays at WARNING; only this library is verbose.
    if root.level == logging.NOTSET or root.level > logging.WARNING:
        root.setLevel(logging.WARNING)
    logging.getLogger("activelearning").setLevel(level)


def _parse_args(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        prog="activelearning",
        description=(
            "Run the active learning loop from one or more YAML config files. "
            "Arguments containing '=' are treated as OmegaConf dotlist overrides; "
            "all other arguments are treated as config file paths merged left to right."
        ),
    )
    parser.add_argument(
        "args",
        nargs="+",
        metavar="config_or_override",
        help=(
            "Config file path(s) and/or key=value overrides. "
            "Example: config/base.yaml config/mf.yaml budget.available_budget=5"
        ),
    )
    return parser.parse_known_args(argv)


def process_arguments(
    argv: Sequence[str] | None = None,
    *,
    dropped_settings: list[str] | None = None,
) -> tuple[DictConfig, "ActiveLearningConfig", list[Path], list[str]]:
    """Parse CLI arguments, load configs, and validate the merged config.

    A setting nothing reads stops the run; see
    :func:`~activelearning.utils.unknown_settings.check_unknown_settings`.
    The leftovers of a section whose ``type`` an override changed are removed
    from the returned raw config, and appended to ``dropped_settings`` if given.
    """
    args, unknown = _parse_args(argv)

    configs = [arg for arg in args.args if "=" not in arg]
    overrides = [arg for arg in args.args if "=" in arg]

    if unknown:
        import warnings

        warnings.warn(
            f"Unrecognised arguments ignored: {unknown}. "
            "Pass OmegaConf overrides as positional key=value tokens, "
            "e.g. budget.available_budget=10.",
            stacklevel=2,
        )

    if not configs:
        raise ValueError(
            "At least one config file path must be provided. "
            "Arguments containing '=' are interpreted as overrides."
        )

    config_paths = [Path(config).resolve() for config in configs]
    raw_cfg = load_config(
        path=configs if len(configs) > 1 else configs[0],
        overrides=overrides or None,
    )
    bootstrap_logger_backend_imports(OmegaConf.to_container(raw_cfg, resolve=False))

    from activelearning.config import ActiveLearningConfig
    from activelearning.utils.config_loader import parse_config
    from activelearning.utils.unknown_settings import check_unknown_settings

    cfg = parse_config(raw_cfg, ActiveLearningConfig)
    layers = [OmegaConf.load(config) for config in configs]
    if overrides:
        layers.append(OmegaConf.from_dotlist(overrides))
    dropped = check_unknown_settings(layers, raw_cfg, cfg)
    if dropped:
        _module_logger.warning(
            "A later override changed a section's type, so these settings of the "
            "old type are not used and are left out of the logged config: %s.",
            ", ".join(dropped),
        )
        if dropped_settings is not None:
            dropped_settings.extend(dropped)
    return raw_cfg, cfg, config_paths, overrides


def main(argv: Sequence[str] | None = None) -> None:
    """Load config, build components, run the active learning loop."""
    configure_logging()
    dropped_settings: list[str] = []
    raw_cfg, cfg, config_paths, overrides = process_arguments(
        argv, dropped_settings=dropped_settings
    )

    from activelearning.active_learning import active_learning
    from activelearning.runtime import bind_runtime_context
    from activelearning.utils.seeding import set_global_seed

    # Seed before anything is built. runtime.seed was reaching only the
    # components that read it explicitly -- the S3-GFN sampler reseeds per round
    # and the subset selectors carry their own generators -- while NumPy's
    # global RNG and the cuDNN determinism flags were never set at all, so a
    # config advertising seed 42 did not actually govern the whole run.
    set_global_seed(cfg.runtime.seed)

    # Built once and shared: the run writer persists it to disk and the logger
    # sends it to the tracking backend, so the two cannot disagree about what
    # produced the run.
    run_metadata = _build_run_metadata(
        config_paths=config_paths,
        overrides=overrides,
        raw_cfg=raw_cfg,
        cfg=cfg,
        dropped_settings=dropped_settings,
    )
    _warn_on_dirty_working_tree(run_metadata)
    _save_uncommitted_diff(run_metadata, cfg=cfg)

    # Build instances of active learning components from pydantic config models
    dataset = cfg.dataset.build()
    surrogate = cfg.surrogate.build()
    acquisition = cfg.acquisition.build()
    sampler = cfg.sampler.build()
    pool_filter = cfg.pool_filter.build() if cfg.pool_filter is not None else None
    selector = cfg.selector.build()
    oracle = cfg.oracle.build()
    budget = cfg.budget.build()
    checkpoint = cfg.checkpoint.build() if cfg.checkpoint is not None else None
    if checkpoint is not None:
        # Before the logger and the run writer open this run's records.
        checkpoint.claim(run_metadata["config"])
    logger = cfg.logger.build() if cfg.logger is not None else None
    run_writer = (
        cfg.run_writer.build(metadata=run_metadata)
        if cfg.run_writer is not None
        else None
    )
    runtime_context = cfg.runtime.build(logger=logger)

    bind_runtime_context(
        [dataset, surrogate, acquisition, sampler, selector, oracle],
        runtime_context,
    )

    if logger is not None:
        logger.log_config(OmegaConf.to_container(raw_cfg, resolve=True))
        # The VALIDATED config as well, under `effective`. The raw config above
        # is the YAML plus overrides, so anything left to a schema default is
        # absent from it -- with `sampler.loss` unset a run cannot be told from
        # a vargrad one, and the GP's kernel, output scale and pinned mean are
        # invisible unless written out. This dump carries every field, default
        # or not, so a run in the table always says exactly what it ran.
        logger.log_config({"effective": run_metadata["effective_config"]})
        # What the built model objects use beyond these -- library defaults and
        # constants in the code -- follows as `resolved_<component>` once the
        # loop has built them; see monitoring/resolved_settings.py.
        # Provenance too, which until now reached only run_manifest.json on
        # disk. A tracking-backend run that cannot say which commit, which
        # archive file and which encoder checkpoint produced it is not a record
        # of an experiment, and the on-disk manifest is no help once the output
        # directory is moved or deleted. `config` and `effective_config` are
        # omitted here because the two calls above already carry them.
        logger.log_config(
            {
                "cli": run_metadata["cli"],
                "provenance": run_metadata["provenance"],
            }
        )
        # The code itself, where it differs from the commit: the digest says two
        # runs differ, and only the patch says how.
        patch_path = run_metadata["provenance"].get("uncommitted_diff_path")
        if patch_path is not None:
            logger.log_file("provenance/code/uncommitted_patch", Path(patch_path))

    # Run active learning campaign
    dataset, total_cost, num_rounds = active_learning(
        dataset=dataset,
        surrogate=surrogate,
        acquisition=acquisition,
        sampler=sampler,
        selector=selector,
        oracle=oracle,
        budget=budget,
        runtime_context=runtime_context,
        run_writer=run_writer,
        diagnostics_config=cfg.diagnostics,
        pool_filter=pool_filter,
        checkpoint=checkpoint,
    )

    print(f"Done. Rounds: {num_rounds} | Total cost: {total_cost:.4f}")


def _build_run_metadata(
    *,
    config_paths: Sequence[Path],
    overrides: Sequence[str],
    raw_cfg: Any,
    cfg: Any = None,
    dropped_settings: Sequence[str] = (),
) -> dict[str, Any]:
    """Build compact reproducibility metadata from the CLI inputs."""
    resolved_config = OmegaConf.to_container(raw_cfg, resolve=True)
    return {
        "config": resolved_config,
        # Every field including the defaults the raw config leaves out, so the
        # on-disk record identifies the run as completely as the W&B one.
        "effective_config": None if cfg is None else _effective_config(cfg),
        "cli": {
            "command": _format_activelearning_command(config_paths, overrides),
            "config_files": [_display_path(path) for path in config_paths],
            "config_overrides": list(overrides),
        },
        "provenance": {
            "git_commit_sha": _git_commit_sha(),
            # A SHA describes the code only if the tree matched it.
            **_git_working_tree_state(),
            **_untracked_code_files(),
            "settings_dropped_after_type_change": list(dropped_settings),
            "resolved_config_md5": _stable_md5(resolved_config),
            "input_files": _collect_input_files(config_paths, resolved_config),
            # A commit identifies the code; it does not identify what ran it.
            # Across a multi-month study the cluster's modules and the
            # environment move underneath a fixed SHA, and a number that cannot
            # say which torch produced it cannot be defended later.
            "environment": _environment_record(),
            # Which Slurm job this was, so the run directory points at the
            # .out/.err that hold its OOM traces, warnings and timings. Matched
            # by timestamp otherwise, which is guesswork once two runs overlap.
            "slurm": _slurm_record(),
        },
    }


#: What ``effective.sampler.beta`` and ``log_score_floor`` read when the reward
#: scale is re-derived each round. The validated config still holds their unused
#: schema defaults (50 and none), which a run table would show as what ran. The
#: values trained with are the round metrics
#: ``sampler/s3gfn/reward/calibration/beta`` and ``.../log_score_floor``.
_CALIBRATED_EACH_ROUND = "calibrated each round"


def _effective_config(cfg: Any) -> dict[str, Any]:
    """Return the validated config as the run records it, defaults included."""
    effective = cfg.model_dump(mode="json")
    sampler = effective.get("sampler")
    if isinstance(sampler, dict) and sampler.get("reward_calibration"):
        sampler["beta"] = _CALIBRATED_EACH_ROUND
        sampler["log_score_floor"] = _CALIBRATED_EACH_ROUND
    return effective


#: Slurm environment variables worth recording. The job id is what links a run
#: to its scheduler logs; the rest identify the hardware the numbers came from,
#: which a GPU-model-dependent memory ceiling makes material.
_SLURM_ENVIRONMENT_KEYS = (
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_JOB_NAME",
    "SLURM_JOB_ACCOUNT",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST",
    "SLURM_CPUS_PER_TASK",
    "SLURM_MEM_PER_NODE",
    "SLURM_GPUS",
    "SLURM_JOB_GPUS",
    "SLURM_SUBMIT_DIR",
)

#: Packages whose version changes the numbers rather than the logging. Recorded
#: by name so a missing one is absent rather than crashing the record.
_RECORDED_PACKAGES = (
    "torch",
    "gpytorch",
    "botorch",
    "numpy",
    "scipy",
    "pandas",
    "rdkit",
    "transformers",
    "wandb",
    "matplotlib",
    "huggingface_hub",
    "pydantic",
    "omegaconf",
    # What turns a molecule into the features the surrogate sees.
    "minimol",
    "graphium",
    "torch_geometric",
)


def _environment_record() -> dict[str, Any]:
    """Return the interpreter, host, CUDA and package versions of this run.

    Everything here is best-effort: a missing package or an import that fails
    is recorded as ``None`` rather than raising, because provenance must never
    be the reason a run does not start.
    """
    record: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "executable": sys.executable,
        "packages": {},
    }
    for name in _RECORDED_PACKAGES:
        try:
            record["packages"][name] = version(name)
        except PackageNotFoundError:
            record["packages"][name] = None
    try:
        import torch

        record["torch_cuda_version"] = torch.version.cuda
        record["cuda_available"] = bool(torch.cuda.is_available())
        record["gpu_names"] = (
            [
                torch.cuda.get_device_properties(index).name
                for index in range(torch.cuda.device_count())
            ]
            if torch.cuda.is_available()
            else []
        )
    except Exception:  # pragma: no cover - torch is always present in practice
        record["torch_cuda_version"] = None
        record["cuda_available"] = None
        record["gpu_names"] = []
    return record


def _slurm_record() -> dict[str, str] | None:
    """Return the Slurm variables this job was given, or None outside Slurm."""
    present = {
        key: value
        for key in _SLURM_ENVIRONMENT_KEYS
        if (value := os.environ.get(key)) is not None
    }
    return present or None


#: Filename of the saved working-tree patch, inside the run's output directory.
_UNCOMMITTED_PATCH_NAME = "uncommitted.patch"


def _warn_on_dirty_working_tree(run_metadata: dict[str, Any]) -> None:
    """Say loudly, at startup, that the recorded commit is not what is running."""
    provenance = run_metadata.get("provenance", {})
    if not provenance.get("dirty"):
        return
    paths = provenance.get("dirty_paths") or []
    _module_logger.warning(
        "Working tree differs from HEAD (%s): %d tracked file(s) modified -- %s. "
        "The recorded commit %s does NOT describe the code being run. The diff "
        "is saved beside the run outputs as %s and its md5 is in the run's "
        "provenance, but committing before a long run is the only way to make "
        "the run reproducible from the commit alone.",
        provenance.get("git_commit_sha"),
        len(paths),
        ", ".join(paths[:10]) + (", ..." if len(paths) > 10 else ""),
        provenance.get("git_commit_sha"),
        _UNCOMMITTED_PATCH_NAME,
    )


def _save_uncommitted_diff(run_metadata: dict[str, Any], *, cfg: Any) -> None:
    """Write the code that differs from the commit beside the run's outputs.

    The patch holds the tracked changes and, as new files, the untracked code
    and config files the provenance lists. The digest in the provenance
    distinguishes two dirty runs; the patch itself is what lets one be
    reconstructed, and :func:`main` uploads it to the tracking backend. Nothing
    here is allowed to fail a run: a run that cannot record its diff is worse
    off, not broken.
    """
    provenance = run_metadata.get("provenance", {})
    untracked = provenance.get("untracked_files_in_patch") or []
    if not provenance.get("dirty") and not untracked:
        return
    output_dir = getattr(getattr(cfg, "run_writer", None), "output_dir", None)
    if output_dir is None:
        _module_logger.warning(
            "No run_writer output directory, so the working-tree patch cannot be "
            "saved. Only its md5 is recorded."
        )
        return
    diff = (_git_uncommitted_diff() or "") if provenance.get("dirty") else ""
    if untracked:
        root = _git_root()
        if root is not None:
            diff += "".join(_git_new_file_diff(root, name) for name in untracked)
    if not diff:
        return
    try:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        patch_path = destination / _UNCOMMITTED_PATCH_NAME
        patch_path.write_text(diff, encoding="utf-8")
    except OSError as error:
        _module_logger.warning("Could not save the working-tree patch: %s", error)
        return
    run_metadata["provenance"]["uncommitted_diff_path"] = _display_path(patch_path)
    run_metadata["provenance"]["uncommitted_patch_md5"] = _stable_text_md5(diff)


#: Untracked files that can change what a run does, so their contents go into the
#: saved patch: code and config under these directories or at the top level.
_CODE_DIRECTORIES = ("src/", "config/", "scripts/", "jobs/")
_CODE_SUFFIXES = (".py", ".yaml", ".yml", ".sh", ".toml")
_MAX_PATCHED_FILE_BYTES = 1024 * 1024

#: File names never copied into the patch, which is uploaded to the tracking
#: backend. ``tokenizer.py`` and the like do not match.
_SECRET_NAME = re.compile(
    r"(^|[_.-])(secrets?|credentials?|passwords?|api_?keys?|tokens?)([_.-]|$)|\.env",
    re.IGNORECASE,
)


def _git_root() -> Path | None:
    """Return the repository's top directory, or ``None`` outside one."""
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return Path(result.stdout.strip())


def _untracked_code_files() -> dict[str, list[str]]:
    """Return the untracked files the patch will hold, and those it leaves out.

    ``git status`` collapses an untracked directory to its name, so this lists
    the files themselves. Ignored files are not listed.

    Returns
    -------
    dict
        ``untracked_files_in_patch`` and ``untracked_files_skipped``, the second
        naming why each code file was left out.
    """
    included: list[str] = []
    skipped: list[str] = []
    record = {
        "untracked_files_in_patch": included,
        "untracked_files_skipped": skipped,
    }
    root = _git_root()
    if root is None:
        return record
    result = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        check=False,
        capture_output=True,
        text=True,
        cwd=root,
    )
    if result.returncode != 0:
        return record
    for name in sorted(filter(None, result.stdout.split("\0"))):
        in_code_directory = "/" not in name or name.startswith(_CODE_DIRECTORIES)
        if not in_code_directory or not name.endswith(_CODE_SUFFIXES):
            continue
        try:
            size = (root / name).stat().st_size
        except OSError:
            skipped.append(f"{name} (unreadable)")
            continue
        if _SECRET_NAME.search(Path(name).name):
            skipped.append(f"{name} (its name suggests a secret)")
        elif size > _MAX_PATCHED_FILE_BYTES:
            skipped.append(f"{name} (over {_MAX_PATCHED_FILE_BYTES} bytes)")
        else:
            included.append(name)
    return record


def _git_new_file_diff(root: Path, name: str) -> str:
    """Return an untracked file as a patch that creates it."""
    result = subprocess.run(
        ["git", "diff", "--no-index", "--", "/dev/null", name],
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        cwd=root,
    )
    # With --no-index, 1 means the files differ, which is the expected result.
    return result.stdout if result.returncode in (0, 1) else ""


def _format_activelearning_command(
    config_paths: Sequence[Path],
    overrides: Sequence[str],
) -> str:
    """Return a shell-friendly reproduction command for the current run."""
    args = [_display_path(path) for path in config_paths] + list(overrides)
    return "activelearning " + " ".join(shlex.quote(arg) for arg in args)


def _git_commit_sha() -> str | None:
    """Return the current Git commit SHA when available."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha or None


def _git_working_tree_state() -> dict[str, Any]:
    """Return how the working tree differs from HEAD, if at all.

    A commit SHA alone does not identify the code that ran: a run launched from
    a modified tree records a SHA describing something else, and nothing in the
    run says so. This reports the difference so a run can be trusted or
    distrusted on its own evidence.

    Tracked modifications and untracked files are reported separately and only
    the former set ``dirty``. An untracked file does not change what the
    recorded commit means -- this repository habitually carries a few unfinished
    job scripts -- so counting them as dirty would make the flag meaningless.

    Returns
    -------
    dict
        ``dirty`` (None when git is unavailable), ``dirty_paths``,
        ``untracked_paths`` and ``uncommitted_diff_md5``, the digest of
        ``git diff HEAD`` that distinguishes two runs from differently modified
        trees.
    """
    unknown: dict[str, Any] = {
        "dirty": None,
        "dirty_paths": [],
        "untracked_paths": [],
        "uncommitted_diff_md5": None,
    }
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    if status.returncode != 0:
        return unknown

    dirty_paths: list[str] = []
    untracked_paths: list[str] = []
    for line in status.stdout.splitlines():
        if not line.strip():
            continue
        # Porcelain v1: two status characters, a space, then the path.
        entry = line[3:].strip()
        if line.startswith("??"):
            untracked_paths.append(entry)
        else:
            dirty_paths.append(entry)

    state: dict[str, Any] = {
        "dirty": bool(dirty_paths),
        "dirty_paths": sorted(dirty_paths),
        "untracked_paths": sorted(untracked_paths),
        "uncommitted_diff_md5": None,
    }
    if dirty_paths:
        state["uncommitted_diff_md5"] = _stable_text_md5(_git_uncommitted_diff() or "")
    return state


def _git_uncommitted_diff() -> str | None:
    """Return the full diff of the working tree against HEAD, staged included."""
    result = subprocess.run(
        ["git", "diff", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout


def _collect_input_files(
    config_paths: Sequence[Path],
    resolved_config: Any,
) -> list[dict[str, str]]:
    """Collect explicit input files and their hashes for reproducibility."""
    seen_paths: set[Path] = set()
    recorded_files: list[dict[str, str]] = []

    for path in config_paths:
        if path.is_file() and path not in seen_paths:
            recorded_files.append(_file_record(path))
            seen_paths.add(path)

    for candidate, is_directory in _iter_config_file_candidates(resolved_config):
        resolved_candidate = _resolve_existing_path(candidate, directory=is_directory)
        if resolved_candidate is None or resolved_candidate in seen_paths:
            continue
        recorded_files.append(_file_record(resolved_candidate))
        seen_paths.add(resolved_candidate)

    return recorded_files


#: Config keys whose string values name an input FILE worth recording.
#: Matched on the key, not the value, because a config is full of strings and
#: only these are inputs. Extended past the original four generic names after
#: an audit of sf-10round-5000dock-5000steps-seed42, whose manifest recorded
#: three files and silently omitted the rest: the MiniMol checkpoint that
#: defines the GP's entire feature space, the fixed-feature store and the SMILES
#: list that fixes its row order, the GFN prior, and the DOCK3 installation.
#: A value that is not an existing file -- a Hugging Face hub id under
#: ``model_name_or_path``, say -- resolves to nothing and is skipped.
_INPUT_FILE_KEYS = frozenset(
    {
        "path",
        "config_path",
        "file",
        "file_path",
        "checkpoint_path",
        "state_path",
        "initial_state_path",
        "hyperparameters_path",
        "store_path",
        "smiles_path",
        "model_name_or_path",
        "tokenizer_name_or_path",
        "indock_template",
        "dock64_exe",
        "dockenv_sh",
    }
)

#: Config keys naming an input DIRECTORY. Recorded by path alone: hashing a tree
#: means walking it, and the DOCK3 dockfiles directory is shared, large and not
#: ours. Naming it still tells a reader which installation was used.
_INPUT_DIR_KEYS = frozenset({"package_path", "dockfiles_dir"})

#: Keys that name where a run WRITES. Never recorded as inputs.
_OUTPUT_KEYS = frozenset({"output_dir", "log_dir", "cache_dir", "subset_dir", "refit_dir"})


def _iter_config_file_candidates(
    value: Any, key: str | None = None
) -> Iterator[tuple[str, bool]]:
    """Yield ``(path, is_directory_key)`` for input-like config values.

    Output destinations are skipped: recording them as inputs would hash this
    run's own artifacts and change the provenance from one run to the next.
    """
    if isinstance(value, dict):
        for child_key, child_value in value.items():
            if child_key in _OUTPUT_KEYS:
                continue
            yield from _iter_config_file_candidates(child_value, child_key)
        return

    if isinstance(value, list):
        for child_value in value:
            yield from _iter_config_file_candidates(child_value, key)
        return

    if not isinstance(value, str):
        return
    if key in _INPUT_FILE_KEYS:
        yield value, False
    elif key in _INPUT_DIR_KEYS:
        yield value, True


def _resolve_existing_path(path_like: str, *, directory: bool = False) -> Path | None:
    """Resolve a config path against the working directory if it exists.

    Symlinks are followed, because the fixed-feature store is a link into
    project space and the target is the input that matters.
    """
    candidate = Path(path_like).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        candidate = candidate.resolve()
    except OSError:
        return None
    if directory:
        return candidate if candidate.is_dir() else None
    return candidate if candidate.is_file() else None


def _resolve_existing_file(path_like: str) -> Path | None:
    """Resolve a config path to an existing file, or ``None``."""
    return _resolve_existing_path(path_like, directory=False)


#: Files above this size are identified by size and mtime rather than a digest.
#: The fixed-feature store is 20.5 GB on a networked filesystem; hashing it at
#: every run start would read all of it for no gain, since nothing rewrites it
#: in place. The threshold is above every other input the AmpC configs name --
#: the largest are the 33 MB MiniMol checkpoint and the 23 MB held-out set --
#: so those are still hashed.
_MAX_HASHED_BYTES = 256 * 1024 * 1024


def _file_record(path: Path) -> dict[str, Any]:
    """Return a path, size and digest record for one input.

    ``md5`` is ``None`` for a directory or an oversized file, and
    ``md5_skipped`` then says why. A null digest must never read as "this input
    was unchanged".
    """
    record: dict[str, Any] = {"path": _display_path(path)}
    try:
        stat = path.stat()
    except OSError as error:
        record["md5"] = None
        record["md5_skipped"] = f"could not stat: {error.strerror or error}"
        return record

    if path.is_dir():
        record["kind"] = "directory"
        record["md5"] = None
        code = _directory_code_digest(path)
        record["md5_skipped"] = (
            "directory; only its Python files are hashed"
            if code
            else "directory; recorded by path only"
        )
        record.update(code)
        return record

    record["bytes"] = stat.st_size
    record["mtime"] = datetime.fromtimestamp(
        stat.st_mtime, tz=timezone.utc
    ).isoformat()
    if stat.st_size > _MAX_HASHED_BYTES:
        record["md5"] = None
        record["md5_skipped"] = (
            f"larger than {_MAX_HASHED_BYTES} bytes; identified by size and mtime"
        )
        return record
    try:
        record["md5"] = _file_md5(path)
    except OSError as error:
        record["md5"] = None
        record["md5_skipped"] = f"could not read: {error.strerror or error}"
    return record


#: Above this many Python files a directory is not treated as one package.
_MAX_CODE_FILES = 500


def _directory_code_digest(directory: Path) -> dict[str, Any]:
    """Return one SHA-256 over a directory's Python files, if it holds any.

    For a code package a config points at, such as the MiniMol encoder's, which
    git ignores: its path alone does not say which version ran. Only ``.py``
    files are read, so data beside them costs nothing.

    Returns
    -------
    dict
        ``code_sha256`` and ``code_files``; ``code_sha256_skipped`` with the
        reason if it could not be computed; or empty with no Python files.
    """
    digest = hashlib.sha256()
    files: list[Path] = []
    try:
        for candidate in directory.rglob("*.py"):
            if "__pycache__" in candidate.parts:
                continue
            files.append(candidate)
            if len(files) > _MAX_CODE_FILES:
                return {
                    "code_sha256": None,
                    "code_sha256_skipped": f"over {_MAX_CODE_FILES} Python files",
                }
        for candidate in sorted(files):
            digest.update(candidate.relative_to(directory).as_posix().encode())
            digest.update(b"\0")
            digest.update(candidate.read_bytes())
            digest.update(b"\0")
    except OSError as error:
        return {
            "code_sha256": None,
            "code_sha256_skipped": f"could not read: {error.strerror or error}",
        }
    if not files:
        return {}
    return {"code_sha256": digest.hexdigest(), "code_files": len(files)}


def _display_path(path: Path) -> str:
    """Prefer repository-relative paths when possible."""
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path.resolve())


def _file_md5(path: Path) -> str:
    """Compute the MD5 digest for a file on disk."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_md5(payload: Any) -> str:
    """Compute a deterministic MD5 for a JSON-serializable payload."""
    encoded_payload = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.md5(encoded_payload).hexdigest()


def _stable_text_md5(text: str) -> str:
    """Compute the MD5 digest of a string."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
