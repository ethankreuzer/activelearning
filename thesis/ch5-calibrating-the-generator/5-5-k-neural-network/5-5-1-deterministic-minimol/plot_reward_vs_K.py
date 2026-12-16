"""Change in training reward vs K, one panel each for min, median and max reward.

Reward = per-step batch statistic of the reward's input, max(log g(pProp), floor), as the GP ladder's
reward_min/median/max are of max(log GIBBON, floor). It is recomputed from the unclipped log score of
every training molecule (training_samples_round_0001.csv.gz) and the floor in arm_params.json.
Plotted: end value (mean of the last 100 steps) minus start value (mean of the first 100 steps).
One marker per seed, the line is the seed mean. One colour per model.
This measures how far the policy moved on its own acquisition scale, not molecule quality, and
the log score is a different scale for each model.
Usage: python plot_reward_vs_K.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from arms import KS, LOG_SCORE, TRAINING, arm, ks_for, seed_caption, series, OUT, SURR, CLS_COL, CLS_NAME, STEPS, SAMPLES, floor_for

W = min(100, STEPS // 2)  # steps averaged at each end
STATS = [("reward_min", "min reward"), ("reward_median", "median reward"), ("reward_max", "max reward")]

def delta(col):
    """A series() value function: end-minus-start change in `col` for one arm."""
    def value(s, k, sd):
        d = pd.read_csv(arm(s, k, sd) / SAMPLES, usecols=["step", LOG_SCORE])
        r = d[LOG_SCORE].clip(lower=floor_for(s, k, sd)).groupby(d.step)
        d = r.agg(**{col: col.removeprefix("reward_")})
        assert len(d) == STEPS, f"{s} K={k} s{sd}: {len(d)} training steps, expected {STEPS}"
        return d[col].iloc[-W:].mean() - d[col].iloc[:W].mean()
    return value

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
for c, (col, title) in enumerate(STATS):
    ax = axes[c]
    for s in SURR:
        xs, ys, ks, means = series(s, TRAINING, delta(col))
        ax.scatter(xs, ys, s=22, color=CLS_COL[s], alpha=0.6, zorder=3)
        ax.plot(ks, means, color=CLS_COL[s], lw=1.8,
                label=f"{CLS_NAME[s]} ({seed_caption(s, TRAINING)})")
    ax.set_title(title)
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS, rotation=90, fontsize=8); ax.minorticks_off()
    ax.set_xlabel("K"); ax.grid(alpha=0.3); ax.axhline(0, color="k", lw=0.8)
axes[0].set_ylabel("change in reward, end - start (log score, clipped at the floor)")
axes[0].legend(fontsize=6.5, loc="upper left")
fig.suptitle(f"Change in training reward vs K (end = mean of last {W} steps; start = mean of first {W}; one marker per seed)")
fig.tight_layout()
fig.savefig(OUT / "reward_vs_K.png", dpi=150)
