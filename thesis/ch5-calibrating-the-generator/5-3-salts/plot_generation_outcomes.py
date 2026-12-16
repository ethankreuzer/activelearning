"""What the final generations were, against K, with the "." token allowed and blocked.

One bar per sampler seed (42, 43). Salted = reduced to its largest fragment; unfinished = no end
token within 80 tokens. Parse errors and duplicates, under 0.5% everywhere, are left out.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BLUE, GREY, LIGHT, ORANGE, STYLE, arm, generation, plt, save

KS, SEEDS = (300, 500, 750, 1000), (42, 43)
PARTS = (("clean", BLUE), ("salted", ORANGE), ("unfinished", LIGHT))

with plt.rc_context(STYLE):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, suffix, title in zip(axes, ("", "_nodot"), ('"." allowed', '"." blocked')):
        for i, k in enumerate(KS):
            for j, seed in enumerate(SEEDS):
                g = generation(arm(k, seed, suffix))
                rate = g["reject_rates"]
                salted = rate.get("desalted", 0.0)
                share = {"clean": g["yield"] - salted, "salted": salted,
                         "unfinished": rate.get("unterminated", 0.0)}
                assert 0.994 < sum(share.values()) <= 1.0001, (k, seed, share)
                x, bottom = i + (j - 0.5) * 0.42, 0.0
                for part, colour in PARTS:
                    ax.bar(x, 100 * share[part], 0.38, bottom=bottom, color=colour,
                           edgecolor="white", linewidth=1.0,
                           label=part if i == j == 0 else None)
                    bottom += 100 * share[part]
                ax.text(x, 100 * share["clean"] / 2, f"{100 * share['clean']:.0f}", ha="center",
                        va="center", color="white", fontsize=8)
                print(suffix or "allowed", k, seed, {p: round(v, 3) for p, v in share.items()})
        ax.set_title(title)
        ax.set_xticks(range(len(KS)), KS)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel("$K$")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("share of final generations (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.98))
    save(fig, "generation_outcomes.png")
