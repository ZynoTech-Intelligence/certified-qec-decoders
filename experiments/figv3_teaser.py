"""Fig 2 teaser: exact number of failing fault pairs per decoder and distance, plain and guarded.
Data: results/cert_lange_d{5,7}.json, results/nvidia_d{5,7}_pairs.json (all exhaustive counts)."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from figv3_style import DEC, GRID, INK, MUTED, ROOT, HALF, save

R = ROOT / "results"
lan5, lan7 = json.load(open(R / "cert_lange_d5.json")), json.load(open(R / "cert_lange_d7.json"))
nv5 = {k: len(v) for k, v in json.load(open(R / "nvidia_d5_pairs.json")).items()}
nv7 = {k: len(v) for k, v in json.load(open(R / "nvidia_d7_pairs.json")).items()}
# label, colour, d5, d7, guarded d5 (enumerated), guarded d7 (enumerated or None = by theorem)
data = [
    ("Lange\nGNN", "Lange", lan5["plain"]["failures"]["2"], lan7["plain"]["failures"]["2"],
     lan5["guarded"]["failures"]["2"], lan7["guarded"]["failures"]["2"]),
    ("NVIDIA\nFast", "Fast", nv5["Fast"], nv7["Fast"], nv5["Fast+guard"], None),
    ("NVIDIA\nAccurate", "Accurate", nv5["Accurate"], nv7["Accurate"], nv5["Accurate+guard"], None),
    ("PyMatch.\n(NVIDIA)", "MWPM", nv5["PyMatching"], nv7["PyMatching"], nv5["PyMatching+guard"], None),
]
assert all(r[4] == 0 for r in data) and data[0][5] == 0

fig = plt.figure(figsize=(HALF, 2.85))
ax = fig.add_axes([0.17, 0.36, 0.82, 0.61])
ag = fig.add_axes([0.17, 0.235, 0.82, 0.07], sharex=ax)
x = np.arange(len(data)); w = 0.34
for i, (lab, k, a, b, ga, gb) in enumerate(data):
    for dx, v, light in [(-w / 2 - 0.01, a, False), (w / 2 + 0.01, b, True)]:
        if v:
            ax.bar(i + dx, v, w, bottom=0, color="white" if light else DEC[k], ec=DEC[k], lw=0.9,
                   hatch="////" if light else None, zorder=2)
        ax.text(i + dx, v * 1.25 if v else 0.62, f"{v:,}", ha="center", va="bottom", fontsize=7.5,
                color=INK if v else MUTED)
    for dx, v in [(-w / 2 - 0.01, ga), (w / 2 + 0.01, gb)]:
        ag.text(i + dx, 0.5, "0" if v == 0 else "0$^{\\dagger}$", ha="center", va="center", fontsize=7.5,
                color=DEC["Guarded"], fontweight="bold")
ax.set_yscale("log"); ax.set_ylim(0.5, 4000)
ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1000"])
ax.set_ylabel("failing fault pairs (exact)")
ax.grid(axis="x", visible=False)
ax.tick_params(axis="x", length=0, labelbottom=False)
ax.legend(handles=[Patch(fc="#555", ec="#555", label="d = 5"), Patch(fc="white", ec="#555", hatch="////", label="d = 7")],
          loc="upper right", ncol=2, handlelength=1.3, columnspacing=1.0, borderaxespad=0.2)
ag.add_patch(Rectangle((0, 0), 1, 1, transform=ag.transAxes, fc="#EAF5F0", ec="none", zorder=0))
ag.set_ylim(0, 1); ag.set_yticks([]); ag.grid(False)
for s in ag.spines.values():
    s.set_visible(False)
ag.set_ylabel("+ guard", rotation=0, ha="right", va="center", fontsize=7.5, color=DEC["Guarded"], labelpad=4)
ag.set_xticks(x); ag.set_xticklabels([r[0] for r in data], fontsize=7.5)
ag.tick_params(axis="x", length=0, pad=5)
ag.set_xlim(-0.55, len(data) - 0.45)
fig.text(0.99, 0.005, "$^{\\dagger}$by Prop. 2 (circuit distance $\\geq$7 checked exactly);\nall other counts by enumeration",
         ha="right", va="bottom", fontsize=7, color=MUTED)
save(fig, "fig2_teaser")
