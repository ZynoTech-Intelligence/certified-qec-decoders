"""Fig 9: d=7 LER near the crossover. Lines: computed curves (35_ler_curves_v3.py, bands shaded).
Points: direct stratified simulation (31_stratified_d7.py / 31b), 95% intervals."""
import json

import matplotlib.pyplot as plt
import numpy as np

from figv3_style import DEC, HALF, ROOT, WIDE, panel, save

old = json.load(open(ROOT / "results/ler_curves_final.json"))["7"]["fine"]
new = json.load(open(ROOT / "results/stratified_d7_summary.json"))["rows"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.4), layout="constrained")
P = np.array([r["p"] for r in old])
m = (P >= 1e-4) & (P <= 5e-4)
for k, c, lab in (("MWPM", DEC["MWPM"], "MWPM"), ("GNN", DEC["Lange"], "GNN"), ("GNN+guard", DEC["Guarded"], "GNN + guard")):
    ax.plot(P[m], [old[i][k] for i in np.flatnonzero(m)], color=c, lw=1.0, alpha=0.7, label=f"{lab} (computed)")
    x = np.array([r["p"] for r in new]); y = np.array([r[k]["ler"] for r in new])
    lo = np.array([r[k]["lo"] for r in new]); hi = np.array([r[k]["hi"] for r in new])
    off = {"MWPM": 0.97, "GNN": 1.0, "GNN+guard": 1.03}[k]
    ax.errorbar(x * off, y, yerr=[y - lo, hi - y], fmt="o", color=c, ms=3.5, capsize=2, elinewidth=0.8, mec="white", mew=0.4)
v2 = json.load(open(ROOT / "results/ler_curves_final_v2.json"))["7"]["fine"]
P2 = np.array([r["p"] for r in v2]); m2 = (P2 >= 1e-4) & (P2 <= 5e-4)
ax.plot(P2[m2], [v2[i]["GNN"] for i in np.flatnonzero(m2)], color=DEC["Lange"], lw=0.9, ls=(0, (3, 2)),
        label="GNN, 594 known triples only")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("physical error rate $p$"); ax.set_ylabel("logical error rate")
ax.legend(fontsize=6.5, loc="upper left"); panel(ax, "a")
x = np.array([r["p"] for r in new])
for key, c, lab in (("ratio_gnn_mwpm", DEC["Lange"], "GNN / MWPM"), ("ratio_guard_mwpm", DEC["Guarded"], "GNN + guard / MWPM")):
    y = np.array([r[key]["point"] for r in new]); lo = np.array([r[key]["lo"] for r in new]); hi = np.array([r[key]["hi"] for r in new])
    bx.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", color=c, ms=3.5, capsize=2, lw=1.0, label=lab)
bx.axhline(1, color="#4b5563", lw=0.8, ls=(0, (2, 2)))
bx.set_xscale("log"); bx.set_xlabel("physical error rate $p$"); bx.set_ylabel("ratio to MWPM (direct)")
bx.legend(fontsize=6.5); panel(bx, "b")
save(fig, "fig9_stratified")
