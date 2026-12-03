"""Inset for Fig 1 panel 5: LER vs p at d=7 (MWPM, Lange GNN, guarded GNN), from results/ler_curves_final.json.
Writes figures/src/fig1_inset_ler.pdf, embedded by figures/src/fig1_overview.tex."""
import json

import matplotlib.pyplot as plt
import numpy as np

from figv3_style import DEC, INK, ROOT

cur = json.load(open(ROOT / "results/ler_curves_final.json"))
rows = cur["7"]["rows"]
p = np.array([r["p"] for r in rows])
fig, ax = plt.subplots(figsize=(1.12, 1.36))
fig.subplots_adjust(left=0.30, right=0.93, bottom=0.25, top=0.98)
for k, ck, mk in [("MWPM", "MWPM", "o"), ("GNN", "Lange", "s"), ("GNN+guard", "Guarded", "^")]:
    ax.loglog(p, [r[k] for r in rows], "-", color=DEC[ck], marker=mk, ms=2.3, mec="white", mew=0.3, lw=1.1,
              zorder=3 if k != "GNN+guard" else 4)
la, lb, lp = np.log([r["GNN"] for r in rows]), np.log([r["MWPM"] for r in rows]), np.log(p)
for i in range(len(p) - 1):
    s0, s1 = la[i] - lb[i], la[i + 1] - lb[i + 1]
    if s0 * s1 < 0:
        f = s0 / (s0 - s1)
        xc, yc = np.exp(lp[i] + f * (lp[i + 1] - lp[i])), np.exp(la[i] + f * (la[i + 1] - la[i]))
        ax.plot(xc, yc, "o", ms=5, mfc="none", mec=INK, mew=0.7, zorder=5)
        print("crossover", xc)
ax.text(1.1e-5, 1.2e-9, "slope 2", color=DEC["Lange"], fontsize=6.2, rotation=18, ha="left", va="bottom")
ax.text(2.2e-4, 2e-11, "slope 4", color=DEC["Guarded"], fontsize=6.2, rotation=48, ha="left", va="top")
ax.set_xticks([1e-5, 1e-4, 1e-3]); ax.set_yticks([1e-12, 1e-8, 1e-4])
ax.set_ylim(3e-14, 1e-3)
ax.minorticks_off()
ax.tick_params(labelsize=6.2, pad=1.2, length=2)
ax.set_xlabel("physical error p", fontsize=6.5, labelpad=1)
ax.set_ylabel("logical error rate", fontsize=6.5, labelpad=0)
ax.grid(lw=0.35)
fig.savefig(ROOT.parent / "figures/src/fig1_inset_ler.pdf", transparent=True)
fig.savefig("/tmp/claude-1000/s/985755017248/scratchpad/inset.png", dpi=300)
