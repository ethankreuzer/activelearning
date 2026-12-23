"""Which arms of the deterministic MiniMol K ladder exist on disk, for the RTB figures in this folder.

Same as ../arms.py except the default suffix: these are the RTB arms (`_nodot-rtb`), trained with the "." token blocked and sampler.loss=rtb. Mirrors the GP RTB ladder in 5-6-3-k-ladder/rtb/.

Copied from ../5-5-2-minimol-ucb/ladder/arms.py, itself a copy of ../../5-6-gaussian-process-arms/5-6-3-k-ladder/vargrad-before/arms.py; three MiniMol models
take the place of the three GP surrogates. The ladder is staged (MINIMOL_DET_KLADDER.md): smart47
at K = 300, 500, 750, 1000 with seeds 42 and 43, then decent53 and unique55 at the chosen K only. A
model or K with nothing on disk is left out of every figure, so the same scripts serve each stage.
An arm that hit the attempt cap has training and generation files but no pool.

To draw the figures from another root (the smoke arm), set MINIMOL_LADDER_ROOT,
MINIMOL_LADDER_STEPS, MINIMOL_LADDER_SUFFIX (the arm name's ending) and MINIMOL_FIG_OUT.
"""

import json
import os
import re
from pathlib import Path

REPO = Path("/home/mila/k/kreuzere/activelearning")
ROOT = Path(os.environ.get("MINIMOL_LADDER_ROOT", REPO / "outputs/ampc/k_ladder_minimol_det"))
STEPS = int(os.environ.get("MINIMOL_LADDER_STEPS", 5000))
SUFFIX = os.environ.get("MINIMOL_LADDER_SUFFIX", "_nodot-rtb")  # the RTB arms: "." blocked, sampler.loss=rtb
OUT = Path(os.environ.get("MINIMOL_FIG_OUT", Path(__file__).parent))
OUT.mkdir(parents=True, exist_ok=True)
LOGS = REPO / "slurm_logs"

MODELS = ["smart47", "decent53", "unique55"]
#: Arms are desalted by default, so the suffix is part of the surrogate label.
ALL_SURR = [f"minimol-det-{m}-desalt" for m in MODELS]
CLS_COL = dict(zip(ALL_SURR, ["#4C72B0", "#DD8452", "#55A868"]))
CLS_NAME = {s: m for s, m in zip(ALL_SURR, MODELS)}
CLS_SHORT = {s: m for s, m in zip(ALL_SURR, MODELS)}

# Each model's scored prior sample: the step-0 reference distribution.
PRIOR = Path(os.environ.get("MINIMOL_PRIOR_ROOT", REPO / "outputs/ampc/k_ladder_minimol_det/prior"))
EVAL_CSV = {s: PRIOR / m / "eval/gp_molformer_set.csv" for s, m in zip(ALL_SURR, MODELS)}

ALL_SEEDS = [42, 43]
#: Every rung that might be run; KS below keeps those on disk.
ALL_KS = [30, 100, 200, 300, 500, 750, 1000, 3000]

#: The log-score column the greedy pProp score writes.
LOG_SCORE = "score_pprop_mean_log"

GENERATION = "generation_summary_round_0001.json"
TRAINING = "training_steps_round_0001.csv"
SAMPLES = "training_samples_round_0001.csv.gz"
POOL = "generated_pool_round_0001.csv"
DIVERSITY = "pool_diversity_round_0001.npz"
TRAIN_SIMILARITY = "pool_train_similarity_round_0001.npz"
SCORED = "artifacts/acquisition/general/round_0001/scored_samples.csv"


def arm_name(surrogate, k, seed):
    """The directory name of one arm."""
    return f"kladder_{surrogate}_K{k}_s{seed}_steps{STEPS}{SUFFIX}"


def floor_for(surrogate, k, seed):
    """The arm's log-score floor."""
    return json.loads((arm(surrogate, k, seed) / "arm_params.json").read_text())["log_score_floor"]


def log_for(surrogate, k, seed):
    """The Slurm log holding this arm's generation progress, or None.

    The job script copies it into the arm folder; slurm_logs/ is searched if that is missing.
    """
    paths = sorted(arm(surrogate, k, seed).glob("slurm_*.out"))
    if not paths:
        header = re.compile(rf"^arm\s+{re.escape(arm_name(surrogate, k, seed))}$", re.MULTILINE)
        paths = [p for p in sorted(LOGS.glob("ampc_klm_det_*.out"))
                 if header.search(p.read_text(errors="ignore"))]
    for path in reversed(paths):
        if "Final candidate batch" in path.read_text(errors="ignore"):
            return path
    return None


def generation_progress(surrogate, k, seed):
    """[(molecules_accepted, attempts), ...] through this arm's final generation.

    Parsed from the sampler's progress lines, which are logged at widening intervals
    (every batch for the first three, then every fifth), so the points are not evenly
    spaced in attempts. Empty when no log was found.
    """
    path = log_for(surrogate, k, seed)
    if path is None:
        return []
    pattern = re.compile(
        r"Final candidate batch \d+: (\d+)/\d+ unique candidate\(s\), attempts=(\d+)"
    )
    return [(int(m.group(1)), int(m.group(2)))
            for m in pattern.finditer(path.read_text(errors="ignore"))]


def arm(surrogate, k, seed):
    """Path to one arm's output directory."""
    return ROOT / arm_name(surrogate, k, seed)


def ks_for(surrogate):
    """The K values run for this surrogate."""
    return KS


def seeds_for(surrogate, k, artifact):
    """Seeds of this arm whose `artifact` is on disk, ascending.

    Returns an empty list when the arm was never run, or ran but did not write
    that file -- a caller iterating K values should skip those rather than fail.
    """
    # An arm counts only once its generation summary is written, which is the last thing
    # it does: a run still training has partial files that must not reach a figure.
    return [sd for sd in ALL_SEEDS
            if (arm(surrogate, k, sd) / artifact).exists()
            and (arm(surrogate, k, sd) / GENERATION).exists()]


def series(surrogate, artifact, value):
    """Per-seed points and the per-K seed mean, over a ragged seed grid.

    Parameters
    ----------
    surrogate : str
        Arm surrogate label, e.g. ``minimol-det-smart47-desalt"``.
    artifact : str
        The per-arm file ``value`` reads; decides which seeds count as run.
    value : callable
        ``value(surrogate, k, seed) -> float``.

    Returns
    -------
    tuple
        ``(xs, ys, ks, means)``: ``xs``/``ys`` are one point per seed for a
        scatter, ``ks``/``means`` the seed mean for a line. ``ks`` omits any K
        with no data, so the line never interpolates across a missing rung.
        The number of seeds behind each mean varies by K -- see this module's
        docstring -- so a figure using ``means`` should let the reader count
        the markers.
    """
    xs, ys, ks, means = [], [], [], []
    for k in ks_for(surrogate):
        seeds = seeds_for(surrogate, k, artifact)
        if not seeds:
            continue
        values = [value(surrogate, k, sd) for sd in seeds]
        xs += [k] * len(values)
        ys += values
        ks.append(k)
        means.append(sum(values) / len(values))
    return xs, ys, ks, means


def seed_caption(surrogate, artifact):
    """Seeds behind one surrogate's figure, as a title fragment.

    ``"seeds 42, 43"`` when the grid is square, otherwise it names the K values
    each seed covers, so a title never claims seeds an arm does not have.
    """
    by_seed = {}
    for k in ks_for(surrogate):
        for sd in seeds_for(surrogate, k, artifact):
            by_seed.setdefault(sd, []).append(k)
    if not by_seed:
        return "no seeds"
    everywhere = [sd for sd, ks in by_seed.items() if len(ks) == len(ks_for(surrogate))]
    parts = []
    if everywhere:
        parts.append("seeds " + ", ".join(str(sd) for sd in sorted(everywhere)))
    # Seeds covering the same K values are named once, so four seeds at three
    # shared K values read as "44, 45 at K=200/250/300" and not as two clauses.
    shared = {}
    for sd, ks in by_seed.items():
        if sd not in everywhere:
            shared.setdefault(tuple(ks), []).append(sd)
    for ks in sorted(shared):
        seeds = ", ".join(str(sd) for sd in sorted(shared[ks]))
        parts.append(f"{seeds} at K={'/'.join(str(k) for k in ks)}")
    return "; ".join(parts)


def _ran(surrogate, k):
    return any((arm(surrogate, k, sd) / TRAINING).exists() for sd in ALL_SEEDS)


SURR = [s for s in ALL_SURR if any(_ran(s, k) for k in ALL_KS)]
KS = [k for k in ALL_KS if any(_ran(s, k) for s in ALL_SURR)]
if not SURR:
    raise SystemExit(f"No finished arm under {ROOT} (steps {STEPS}, suffix {SUFFIX!r}).")
