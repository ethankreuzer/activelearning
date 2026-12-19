"""Which K-ladder arms exist on disk, for the figure scripts in this directory.

THESE ARE THE RTB ARMS, not the ones in ../vargrad-before. Every arm here was trained with
sampler.loss=rtb and the fragment separator "." BLOCKED (BLOCK_DOT=1), so its output
directory carries the suffix `_nodot-rtb` and its log_z starts 2 nats below the prior
set's estimate (jobs/k_ladder_mila.sh). The arms in ../vargrad-before are the earlier VarGrad
ladder with "." allowed; the two are not comparable arm for arm, which is why the
figures are rebuilt here rather than extended there.

The ladder is RAGGED and the figure scripts must not assume otherwise:

  ExactGP   seeds 42 and 43 at K = 100, 300 and 1000; seed 42 only at K = 250.
  ELBO      the same.
  PLL       seeds 42 and 43 at K = 100, 300 and 1000; K = 250 was never run for it.

The K = 250 rung and the K = 1000 seed-42 arms came from the two earlier jobs (12235696,
12235697, 2026-12-14), which paired rtb against vargrad; the rest are jobs 12240697-700
of the same night. No arm here hit the 500,000-attempt cap, so unlike the VarGrad ladder
every arm wrote a pool and appears in every figure -- the cap markers the scripts can draw
are kept anyway, so a later rung that does hit the cap is still told apart.

Two differences from ../vargrad-before/arms.py worth knowing when comparing code:

  * The per-step reward columns were renamed between the two ladders. What was
    reward_mean / reward_max / reward_min / reward_median in training_steps_round_0001.csv
    is now log_gibbon_mean / log_gibbon_max / log_gibbon_min / log_gibbon_median, and the
    acq_* columns are gone. REWARD_COL below maps the figure's name to the column.
  * There is no pll-desalt arm: every arm here ran with desalt_largest_fragment=false,
    so the --pll switch of the older scripts is dropped and "pll" is the only PLL label.

The pool-derived .npz files (pool_diversity) are written by scripts/pool_diversity.py as a
separate job -- for these arms, jobs/pool_diversity_rtb_mila.sh, since the script's default
glob does not match the `_nodot-rtb` suffix. Pool violin figures are empty until it has run.

Rather than hard-code any of this, a script names the file it reads and asks
seeds_for() which seeds actually have it. Adding seeds or K values later means
running the arms, not editing the figures.
"""

import re
from pathlib import Path

REPO = Path("/home/mila/k/kreuzere/activelearning")
ROOT = REPO / "outputs/ampc/k_ladder"
LOGS = REPO / "slurm_logs"

# Every arm in this directory carries this suffix; it is what separates the RTB,
# "."-blocked ladder from the VarGrad one sharing the same output root.
SUFFIX = "_nodot-rtb"

# The fitted surrogate each arm restored, for its scored prior sample. That CSV is the
# step-0 reference distribution: the policy is rebuilt from the stock prior every round
# (copy.deepcopy of the pretrained policy, sampler.py), so it is the right baseline to
# compare a pool against. Unchanged from the VarGrad ladder -- the same three fits were
# restored -- so pool figures here and in ../vargrad-before share a baseline.
EVAL_CSV = {
    "exactgp": REPO / "outputs/ampc/exact_gp_sweep/n20000_on_pinned/eval/gp_molformer_set.csv",
    "elbo": REPO / "outputs/ampc/variational_gp_sweep/n20000_elbo_on_s10000/eval/gp_molformer_set.csv",
    "pll": REPO / "outputs/ampc/variational_gp_sweep/n20000_pll_on_s10000/eval/gp_molformer_set.csv",
}

# Every seed the RTB ladder has used, ascending. Membership is decided per arm by what
# is on disk, so listing a seed here that was never run costs nothing.
ALL_SEEDS = [42, 43]
KS = [100, 250, 300, 1000]
PLL_KS = [100, 300, 1000]  # K = 250 was run for ExactGP and ELBO only

# The per-step reward statistic each figure asks for, by the column that now holds it.
REWARD_COL = {
    "reward_mean": "log_gibbon_mean",
    "reward_max": "log_gibbon_max",
    "reward_min": "log_gibbon_min",
    "reward_median": "log_gibbon_median",
}

# The per-arm files a figure might key off, by the artifact it needs.
GENERATION = "generation_summary_round_0001.json"
TRAINING = "training_steps_round_0001.csv"
POOL = "generated_pool_round_0001.csv"
DIVERSITY = "pool_diversity_round_0001.npz"
TRAIN_SIMILARITY = "pool_train_similarity_round_0001.npz"
SCORED = "artifacts/acquisition/general/round_0001/scored_samples.csv"

_LOG_INDEX = None


def log_for(surrogate, k, seed):
    """The Slurm log holding this arm's generation progress, or None.

    Arms were submitted by several different job scripts, so the file name does not
    identify the arm; each log names it on its own 'arm  kladder_...' header line.
    The directory is scanned once and cached.
    """
    global _LOG_INDEX
    if _LOG_INDEX is None:
        _LOG_INDEX = {}
        header = re.compile(r"^arm\s+(kladder_\S+)", re.MULTILINE)
        for path in sorted(LOGS.glob("*.log")) + sorted(LOGS.glob("*.out")):
            try:
                text = path.read_text(errors="ignore")
            except OSError:
                continue
            if "Final candidate batch" not in text:
                continue
            found = header.search(text)
            if found:
                _LOG_INDEX.setdefault(found.group(1), path)
    return _LOG_INDEX.get(f"kladder_{surrogate}_K{k}_s{seed}_steps5000{SUFFIX}")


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
    return ROOT / f"kladder_{surrogate}_K{k}_s{seed}_steps5000{SUFFIX}"


def ks_for(surrogate):
    """The K values run for this surrogate."""
    return PLL_KS if surrogate.startswith("pll") else KS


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
        Arm surrogate label, e.g. ``"exactgp"`` or ``"pll"``.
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
    # Seeds covering the same K values are named once, so two seeds at three
    # shared K values read as "42, 43 at K=100/300/1000" and not as two clauses.
    shared = {}
    for sd, ks in by_seed.items():
        if sd not in everywhere:
            shared.setdefault(tuple(ks), []).append(sd)
    for ks in sorted(shared):
        seeds = ", ".join(str(sd) for sd in sorted(shared[ks]))
        parts.append(f"{seeds} at K={'/'.join(str(k) for k in ks)}")
    return "; ".join(parts)
