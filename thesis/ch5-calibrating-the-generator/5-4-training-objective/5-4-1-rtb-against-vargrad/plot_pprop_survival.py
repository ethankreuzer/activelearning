"""Figure of 5.4.1: share of molecules with predicted pProp at least x, VarGrad against RTB, at K = 300, 500, 1000.

smart47, "." blocked, dropout on, seeds 42 and 43 (a pool of 100,000 molecules per arm). The target is the
83,811-molecule prior sample reweighted by the reward exp(beta * max(log score, floor)) with the beta and
floor of that K, so it is a function of K and its far tail rests on few molecules; every curve is drawn only
where at least 10 molecules lie at or above x.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import BLUE, GREEN, LIGHT, ROOT, STYLE, arm, json, np, plt, pool_pprop, save  # noqa: E402

KS = (300, 500, 1000)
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
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharex=True, sharey=True)
    handles = {}
    for ax, k in zip(axes, KS):
        params = json.loads((arm(k, 42, "_nodot") / "arm_params.json").read_text())
        weight = np.exp(params["beta"] * np.maximum(score, params["log_score_floor"]))
        weight /= weight.sum()
        curves = [("prior", LIGHT, prior, None), ("target", "black", prior, weight)]
        for suffix, colour, name in (("_nodot", BLUE, "VarGrad policy"), ("_nodot-rtb", GREEN, "RTB policy")):
            for seed in (42, 43):
                curves.append((name, colour, pool_pprop(arm(k, seed, suffix)), None))
        for name, colour, values, w in curves:
            y, mask = share_at_least(values, w), drawn(values)
            line, = ax.plot(xs[mask], y[mask], "-", color=colour, lw=2.0 if name == "target" else 1.4)
            handles.setdefault(name, line)
            print(f"K={k} {name:14s} share >= 4: {y[np.argmin(abs(xs - 4))]:.2f}")
        ax.set_title(f"$K={k}$")
        ax.set_yscale("log")
        ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.grid(alpha=0.25, lw=0.6)
    axes[0].set_ylabel("share of molecules with\npredicted pProp $\\geq x$ (%)")
    axes[1].set_xlabel("predicted pProp $x$")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "pprop_survival.png")
