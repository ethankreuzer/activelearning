"""Which arms of the MC-dropout MiniMol UCB ladder exist on disk, for the figure scripts here.

Copied from ch5-calibrating-the-generator/5-6-gaussian-process-arms/5-6-3-k-ladder/vargrad-before/arms.py; the four kappas take the place of the three surrogates.
The ladder is staged (MINIMOL_UCB_KLADDER_PLAN.md): K = 30, 100, 300 at seed 42 for every kappa,
K = 500, K = 1000 and seed 43 only for some, so a script asks seeds_for() what is on disk. An arm that hit
the attempt cap has training and generation files but no pool.

To draw the figures from another root (the smoke arm), set MINIMOL_LADDER_ROOT,
MINIMOL_LADDER_STEPS, MINIMOL_LADDER_SUFFIX (the arm name's ending) and MINIMOL_FIG_OUT.
"""

import json
import os
import re
from pathlib import Path

REPO = Path("/home/mila/k/kreuzere/activelearning")
ROOT = Path(os.environ.get("MINIMOL_LADDER_ROOT", REPO / "outputs/ampc/k_ladder_minimol_pprop"))
STEPS = int(os.environ.get("MINIMOL_LADDER_STEPS", 5000))
SUFFIX = os.environ.get("MINIMOL_LADDER_SUFFIX", "")
OUT = Path(os.environ.get("MINIMOL_FIG_OUT", Path(__file__).parent))
OUT.mkdir(parents=True, exist_ok=True)
LOGS = REPO / "slurm_logs"
# Arms whose results are not under ROOT (K = 500) are read from here.
SCRATCH = Path("/network/scratch/k/kreuzere/activelearning/k_ladder_minimol_pprop")

KAPPAS = [0, 2]
#: Every pProp-scale arm is desalted, so the suffix is part of the surrogate label.
SURR = [f"minimol-pprop-ucb{k}-desalt" for k in KAPPAS]
CLS_COL = dict(zip(SURR, ["#4C72B0", "#DD8452"]))
CLS_NAME = {f"minimol-pprop-ucb{k}-desalt": f"pProp UCB, kappa = {k}" for k in KAPPAS}
CLS_SHORT = {f"minimol-pprop-ucb{k}-desalt": f"pProp UCB\nkappa = {k}" for k in KAPPAS}

# Each kappa's scored prior sample: the step-0 reference distribution. Its mean and std columns
# are from 100 passes, as a pool is scored, and are the same for every kappa.
PRIOR = REPO / "outputs/ampc/k_ladder_minimol_pprop/prior"
EVAL_CSV = {f"minimol-pprop-ucb{k}-desalt": PRIOR / f"kappa{k}/eval/gp_molformer_set.csv"
            for k in KAPPAS}

ALL_SEEDS = [42, 43]
KS = [30, 100, 300, 500, 1000]

#: The log-score column the pProp-scale acquisition writes.
LOG_SCORE = "score_pprop_ucb_log"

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
        paths = [p for p in sorted(LOGS.glob("klm_pprop_*.log")) + sorted(LOGS.glob("ampc_klm_pprop_*.out"))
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
    name = arm_name(surrogate, k, seed)
    if not (ROOT / name / GENERATION).exists() and (SCRATCH / name).exists():
        return SCRATCH / name
    return ROOT / name


def ks_for(surrogate):
    """The K values run for this surrogate."""
    return KS


def seeds_for(surrogate, k, artifact):
    """Seeds of this arm whose `artifact` is on disk, ascending.

    Returns an empty list when the arm was never run, or ran but did not write
    that file -- a caller iterating K values should skip those rather than fail.
    """
    return [sd for sd in ALL_SEEDS if (arm(surrogate, k, sd) / artifact).exists()]


def series(surrogate, artifact, value):
    """Per-seed points and the per-K seed mean, over a ragged seed grid.

    Parameters
    ----------
    surrogate : str
        Arm surrogate label, e.g. ``"exactgp"`` or ``"pll-desalt"``.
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
