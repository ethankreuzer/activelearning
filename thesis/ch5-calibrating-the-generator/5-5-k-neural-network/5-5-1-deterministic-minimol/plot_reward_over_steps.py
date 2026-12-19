"""Min, median and max training reward over the 5,000 steps: one column each, one row per model.

The trajectory behind reward_vs_K.png, which keeps only its two ends. Reward = per-step batch
statistic of max(log score, floor), recomputed from training_samples_round_0001.csv.gz and the
floor in arm_params.json. One colour per K; a line is one seed, a rolling mean over 100 steps.
K scales the reward by beta, which is NOT applied here, so every K is on the same log-score axis.
Usage: python plot_reward_over_steps.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from arms import KS, LOG_SCORE, SAMPLES, TRAINING, arm, floor_for, seeds_for, OUT, SURR, CLS_NAME, STEPS

W = min(100, STEPS // 2)
STATS = ["min", "median", "max"]
COL = dict(zip(KS, plt.cm.viridis([i / max(len(KS), 1) for i in range(len(KS))])))

fig, axes = plt.subplots(len(SURR), 3, figsize=(14, 0.8 + 3.8 * len(SURR)), sharex=True, squeeze=False)
for row, s in enumerate(SURR):
    for k in KS:
        for n, sd in enumerate(seeds_for(s, k, TRAINING)):
            d = pd.read_csv(arm(s, k, sd) / SAMPLES, usecols=["step", LOG_SCORE])
            r = d[LOG_SCORE].clip(lower=floor_for(s, k, sd)).groupby(d.step).agg(STATS)
            assert len(r) == STEPS, f"{s} K={k} s{sd}: {len(r)} training steps, expected {STEPS}"
            for ax, stat in zip(axes[row], STATS):
                ax.plot(r.index, r[stat].rolling(W, min_periods=1).mean(), color=COL[k], lw=1.3,
                        alpha=0.9, label=f"K = {k}" if n == 0 else None)
    for ax, stat in zip(axes[row], STATS):
        ax.grid(alpha=0.3)
        ax.set_title(f"{stat} reward" if row == 0 else "")
    axes[row][0].set_ylabel(f"{CLS_NAME[s]}\nlog score, clipped at the floor")
    axes[row][0].legend(fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel("training step")
fig.suptitle(f"Training reward over steps (rolling mean of {W} steps; one line per seed)")
fig.tight_layout()
fig.savefig(OUT / "reward_over_steps.png", dpi=150)
