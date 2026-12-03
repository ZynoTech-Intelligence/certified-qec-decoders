"""Fig 6: sampled LER with vs without guard. NVIDIA d=5 (nvidia_guard_cost_d5.json) and Lange d=5/7 (floor_lange_d*.json)."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from figv2_style import COL2, DEC, INK, ROOT, save

R = ROOT / "results"
nv = json.load(open(R / "nvidia_guard_cost_d5.json"))
l5 = json.load(open(R / "floor_lange_d5.json"))["rows"]
l7 = json.load(open(R / "floor_lange_d7.json"))["rows"]
panels = [
    ("NVIDIA decoders, d = 5", [(f"{k}", DEC[c], [(r["p"], r[k], r[k + "+guard"], r["shots"]) for r in nv])
                               for k, c in [("PyMatching", "MWPM"), ("Fast", "Fast"), ("Accurate", "Accurate")]]),
    ("Lange GNN, d = 5 and 7", [("d = 5", DEC["Lange"], [(r["p"], r["gnn"], r["guarded"], r["shots"]) for r in l5]),
                                ("d = 7", "#B4531A", [(r["p"], r["gnn"], r["guarded"], r["shots"]) for r in l7])]),
]
fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.5))
for ax, (title, series) in zip(axs, panels):
    for lab, col, pts in series:
        p = np.array([x[0] for x in pts]); a = np.array([x[1] for x in pts]); g = np.array([x[2] for x in pts])
        ax.loglog(p, a, "-", color=col, marker="o", ms=5.5, mec="white", mew=0.8, label=f"{lab}")
        ax.loglog(p, g, "none", marker="D", ms=7.5, mfc="none", mec=DEC["Guarded"], mew=1.4)
    ax.plot([], [], "none", marker="D", ms=7.5, mfc="none", mec=DEC["Guarded"], mew=1.4, label="same + guard")
    ps = sorted({x[0] for _, _, pts in series for x in pts})
    ax.xaxis.set_major_locator(FixedLocator(ps)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v*1e3:g}" for v in ps]))
    ax.set_xlim(ps[0] / 1.15, ps[-1] * 1.15)
    ax.set_title(title, fontweight="bold"); ax.set_xlabel(r"physical error rate p ($\times10^{-3}$)")
    ax.legend(frameon=False, loc="upper left")
axs[0].set_ylabel("logical error rate (sampled)")
rel = max(abs(r[k + "+guard"] - r[k]) / r[k] for r in nv for k in ("PyMatching", "Fast", "Accurate"))
axs[0].text(0.97, 0.05, f"max relative change {100*rel:.1f}%", transform=axs[0].transAxes, ha="right", fontsize=8, color=INK)
axs[1].text(0.97, 0.05, "guarded = plain at every p", transform=axs[1].transAxes, ha="right", fontsize=8, color=INK)
fig.tight_layout()
save(fig, "fig6_guard_cost")
