"""Fig 3: logical error rate vs p at d=5 and d=7 with 95% Wilson bands (results/ler_curves_final.json)."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter

from figv3_style import DEC, FULL, INK, MUTED, ROOT, panel, save

cur = json.load(open(ROOT / "results/ler_curves_final.json"))
S = [("MWPM", "MWPM", "MWPM", "o", "-"), ("GNN", "Lange", "Lange GNN", "s", "-"),
     ("GNN+guard", "Guarded", "Lange GNN + guard", "^", "-")]


def crossings(p, a, b):
    out = []
    la, lb, lp = np.log(a), np.log(b), np.log(p)
    for i in range(len(p) - 1):
        s0, s1 = la[i] - lb[i], la[i + 1] - lb[i + 1]
        if s0 * s1 < 0:
            f = s0 / (s0 - s1)
            out.append((np.exp(lp[i] + f * (lp[i + 1] - lp[i])), np.exp(la[i] + f * (la[i + 1] - la[i]))))
    return out


fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.55), sharey=True, layout="constrained")
for ax, d, letter in zip(axs, ("5", "7"), "ab"):
    rows = cur[d]["rows"]
    p = np.array([r["p"] for r in rows])
    ax.loglog(p, [r["floor"] for r in rows], color=DEC["Floor"], lw=1.0, ls=(0, (1.2, 1.6)),
              label="exact term from failing pairs", zorder=2)
    for k, ck, lab, mk, ls in S:
        y = np.array([r[k] for r in rows])
        ax.fill_between(p, [r[k + "_lo"] for r in rows], [r[k + "_hi"] for r in rows], color=DEC[ck], alpha=0.16, lw=0)
        ax.loglog(p, y, ls, color=DEC[ck], marker=mk, ms=3.6, mec="white", mew=0.5, label=lab, zorder=3)
    # direct-sampling anchors (floor_lange_d*.json): plain GNN and MWPM counted on shots
    fl = [r for r in json.load(open(ROOT / f"results/floor_lange_d{d}.json"))["rows"] if r["p"] <= 2e-3]
    for key, ck in (("mwpm", "MWPM"), ("gnn", "Lange")):
        ax.plot([r["p"] for r in fl], [r[key] for r in fl], "D", ms=3.4, mfc="white", mec=DEC[ck], mew=0.9, zorder=6,
                label="direct sampling" if key == "mwpm" and d == "5" else None)
    xc = cur[d].get("crossover", {}).get("point") if d == "7" else None
    if xc:
        fr = cur[d]["fine"]
        yc = float(np.exp(np.interp(np.log(xc), np.log([r["p"] for r in fr]), np.log([r["MWPM"] for r in fr]))))
        ax.plot(xc, yc, "o", ms=7, mfc="none", mec=INK, mew=0.9, zorder=5)
        ax.annotate(f"crossover\np $\\approx$ {xc*1e4:.1f}$\\times10^{{-4}}$", (xc, yc), xytext=(3.2e-4, 3e-11),
                    fontsize=7.5, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkB=4))
    ax.set_title(f"d = {d}", pad=3)
    panel(ax, letter, x=-0.13 if letter == "a" else -0.05)
    ax.set_xlabel("physical error rate p")
    ax.xaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10))); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([10.0**k for k in range(-13, -2, 2)]); ax.yaxis.set_minor_locator(LogLocator(subs=(1.0,), numticks=30)); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="minor", visible=False)
axs[0].set_ylabel("logical error rate per shot")
axs[0].legend(loc="upper left", handlelength=2.0, borderaxespad=0.3)
save(fig, "fig3_ler")
for d in ("5", "7"):
    print(d, cur[d].get("crossover"))
