"""Fig 5: one certified failing pair of the Lange GNN at d=5, drawn on the space-time detector lattice."""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figv2_style import COL1, COL2, DEC, INK, MUTED, ROOT, save

sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

d = 5
c = surface_code_circuit(d, 0.004)
fm = fault_model(c)
co = c.get_detector_coordinates()
a, b = json.load(open(ROOT / "results/floor_lange_d5.json"))["pairs"][0]
xyz = np.array([co[i] for i in range(fm.H.shape[0])])
da, db = set(np.flatnonzero(fm.H[:, a])), set(np.flatnonzero(fm.H[:, b]))
ts = sorted({int(x) for x in xyz[:, 2]})
show = [t for t in ts if any(xyz[i, 2] == t for i in da | db)]
L = int(fm.L[0, a] ^ fm.L[0, b])
A, B, BOTH = "#0EA5E9", "#E8A317", INK  # fault colours kept apart from decoder palette
w = COL1 if len(show) <= 2 else min(COL2, 1.75 * len(show) + 0.3)
fig, axs = plt.subplots(1, len(show), figsize=(w, 2.15), sharey=True, squeeze=False)
xmin, xmax, ymin, ymax = xyz[:, 0].min(), xyz[:, 0].max(), xyz[:, 1].min(), xyz[:, 1].max()
for ax, t in zip(axs[0], show):
    ax.add_patch(plt.Rectangle((xmin - 1, ymin - 1), xmax - xmin + 2, ymax - ymin + 2, fc="#f5f6fa", ec="none", zorder=0))
    sl = np.flatnonzero(xyz[:, 2] == t)
    ax.scatter(xyz[sl, 0], xyz[sl, 1], s=34, facecolors="white", edgecolors="#b8bcc8", lw=1, zorder=1)
    for S, col, mk in [(da - db, A, "o"), (db - da, B, "s")]:
        idx = [i for i in S if xyz[i, 2] == t]
        if idx:
            ax.scatter(xyz[idx, 0], xyz[idx, 1], s=95, c=col, marker=mk, edgecolors="white", lw=1.3, zorder=3)
    idx = [i for i in da & db if xyz[i, 2] == t]
    if idx:
        ax.scatter(xyz[idx, 0], xyz[idx, 1], s=120, facecolors="none", edgecolors=BOTH, lw=1.8, marker="D", zorder=3)
    ax.set_title(f"round {t}", fontsize=8.5)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlim(xmin - 1.3, xmax + 1.3); ax.set_ylim(ymin - 1.3, ymax + 1.3)
    for s in ax.spines.values():
        s.set_visible(False)
h = [Line2D([], [], ls="none", marker="o", ms=7, mfc=A, mec="white", label=f"fault {a} only"),
     Line2D([], [], ls="none", marker="s", ms=7, mfc=B, mec="white", label=f"fault {b} only"),
     Line2D([], [], ls="none", marker="D", ms=7, mfc="none", mec=BOTH, mew=1.6, label="flipped by both (silent)"),
     Line2D([], [], ls="none", marker="o", ms=6, mfc="white", mec="#b8bcc8", label="quiet detector")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.2, 1, 1))
save(fig, "fig5_failing_pair")
print("pair", a, b, "rounds", show, "shared", sorted(da & db), "logical flip", L)
