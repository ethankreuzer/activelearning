"""Figure of 5.4.1: the VarGrad policy against the distribution it is trained towards, at K = 1000.

smart47, "." blocked, VarGrad, seeds 42 and 43 at each K (a pool of 100,000 molecules per arm). A
curve gives the share of a set of molecules whose predicted pProp is at least x. The target is the
83,811-molecule prior sample reweighted by the reward exp(beta * max(log score, floor)), with the
beta and floor of that K, so the target is a function of K. Its far tail rests on few molecules, so it
is drawn only where at least 10 prior molecules score >= x. Same construction as
../5-4-2-rtb-against-vargrad/plot_pprop_survival.py.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import BLUE, GREY, INK, ROOT, STYLE, arm, json, np, plt, pool_pprop, save  # noqa: E402

with open(ROOT / "prior/smart47/eval/gp_molformer_set.csv", newline="") as handle:
    rows = list(csv.DictReader(handle))
prior = np.array([float(r["pprop_mean"]) for r in rows])
score = np.array([float(r["score_pprop_mean_log"]) for r in rows])
xs = np.arange(0, 6.01, 0.05)


def share_at_least(values, weights=None):
    w = np.full(len(values), 1 / len(values)) if weights is None else weights
    return np.array([100 * w[values >= x].sum() for x in xs])


def drawn(values):
    return np.array([(values >= x).sum() >= 10 for x in xs])


with plt.rc_context(STYLE):
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.plot(xs[drawn(prior)], share_at_least(prior)[drawn(prior)], "-", color=GREY, lw=1.6, label="prior")
    for k, colour in ((1000, BLUE),):
        params = json.loads((arm(k, 42, "_nodot") / "arm_params.json").read_text())
        weight = np.exp(params["beta"] * np.maximum(score, params["log_score_floor"]))
        weight /= weight.sum()
        target = share_at_least(prior, weight)
        ax.plot(xs[drawn(prior)], target[drawn(prior)], "-", color=INK, lw=1.6, label=f"target ($K={k}$)")
        print(f"K={k} target share >= 4:", round(target[np.argmin(abs(xs - 4))], 2))
        for i, seed in enumerate((42, 43)):
            values = pool_pprop(arm(k, seed, "_nodot"))
            y = share_at_least(values)
            ax.plot(xs[drawn(values)], y[drawn(values)], "-", color=colour, lw=1.6,
                    label=f"VarGrad policy ($K={k}$), two seeds" if i == 0 else None)
            print(f"K={k} seed {seed} share >= 4:", round(y[np.argmin(abs(xs - 4))], 2))
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.set_xlabel("predicted pProp $x$")
    ax.set_ylabel("share of molecules with\npredicted pProp $\\geq x$ (%)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "gap_vargrad_vs_target.png")
