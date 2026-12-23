"""Hit rate against the pProp threshold t, one curve per seed, colour per K.
Fraction of molecules with pProp >= t as t rises; the K gap is not an artifact of the 3.5 threshold. Usage: python plot_docked_survival.py
"""
from probe import CUT, COLOUR, KS, SEEDS, STYLE, docked, np, plt, save

plt.rcParams.update(STYLE)
cuts = np.arange(1.0, 5.01, 0.1)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for k in KS:
    for j, s in enumerate(SEEDS):
        v = docked(k, s)
        ax.plot(cuts, [100 * np.mean(v >= c) for c in cuts], color=COLOUR[k], lw=1.5,
                label=f"K = {k}" if j == 0 else None)
ax.axvline(CUT, color="#9A9A9A", lw=0.8, zorder=0)
ax.set_yscale("log"); ax.set_xlabel("pProp threshold $t$"); ax.set_ylabel("% of docked molecules with\ndocked pProp $\\geq t$")
ax.grid(alpha=0.3); ax.legend(frameon=False)
fig.tight_layout()
save(fig, "docked_survival.png")
