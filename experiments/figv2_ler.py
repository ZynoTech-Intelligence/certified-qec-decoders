"""Fig 3: LER vs p at d=5 and d=7 with 95% Wilson bands (results/ler_curves_final.json)."""
import json

import matplotlib.pyplot as plt
import numpy as np

from figv2_style import COL2, DEC, FLOOR, INK, ROOT, save

cur = json.load(open(ROOT / "results/ler_curves_final.json"))
S = [("MWPM", "MWPM", "Matching (MWPM)", "o", "-"), ("GNN", "Lange", "Lange GNN", "s", "-"),
     ("GNN+guard", "Guarded", "Lange GNN + guard", "^", "--")]


def crossings(p, a, b):
    """log-log interpolated p where curve a crosses curve b."""
    out = []
    la, lb, lp = np.log(a), np.log(b), np.log(p)
    for i in range(len(p) - 1):
        s0, s1 = la[i] - lb[i], la[i + 1] - lb[i + 1]
        if s0 * s1 < 0:
            f = s0 / (s0 - s1)
            out.append((np.exp(lp[i] + f * (lp[i + 1] - lp[i])), np.exp(la[i] + f * (la[i + 1] - la[i]))))
    return out


fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.6), sharey=True)
for ax, d in zip(axs, ("5", "7")):
    rows = cur[d]["rows"]
    p = np.array([r["p"] for r in rows])
    for k, ck, lab, mk, ls in S:
        y = np.array([r[k] for r in rows])
        ax.fill_between(p, [r[k + "_lo"] for r in rows], [r[k + "_hi"] for r in rows], color=DEC[ck], alpha=0.18, lw=0)
        ax.loglog(p, y, ls, color=DEC[ck], marker=mk, ms=4.5, mec="white", mew=0.7, label=lab, zorder=3)
    ax.loglog(p, [r["floor"] for r in rows], ":", color=FLOOR, lw=1.6, label="exact term from failing pairs")
    xs = crossings(p, np.array([r["GNN"] for r in rows]), np.array([r["MWPM"] for r in rows]))
    for xc, yc in xs:
        ax.axvline(xc, color=DEC["Lange"], lw=0.9, ls=(0, (2, 2)), alpha=0.8)
        ax.plot(xc, yc, "o", ms=9, mfc="none", mec=INK, mew=1.4, zorder=5)
        ax.annotate(f"crossover\np $\\approx$ {xc:.1e}".replace("e-0", "e-"), (xc, yc), xytext=(xc * 2.6, yc / 60),
                    fontsize=8, ha="left", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
    if not xs:
        ax.text(0.97, 0.05, "no crossover in range", transform=ax.transAxes, ha="right", fontsize=8, color=FLOOR)
    ax.set_title(f"d = {d}", fontweight="bold")
    ax.set_xlabel("physical error rate p")
axs[0].set_ylabel("logical error rate")
h, l_ = axs[0].get_legend_handles_labels()
fig.legend(h, l_, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout()
save(fig, "fig3_ler")
