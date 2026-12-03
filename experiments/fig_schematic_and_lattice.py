"""Fig 1: pipeline schematic. Fig 3: one certified failing pair at d=5 on the detector lattice."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

plt.rcParams.update({"font.size": 9})
INK, MUTED = "#222222", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

# ---------- Fig 1 ----------
fig, ax = plt.subplots(figsize=(6.4, 3.1))
ax.set_xlim(0, 8.6); ax.set_ylim(-0.9, 3.4); ax.axis("off")


def box(x, y, w, h, text, col, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                lw=1.6, ec=col, fc=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontsize=8.5)


def arrow(x1, y1, x2, y2, col=MUTED, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 lw=1.3, color=col, linestyle=ls))


box(0.1, 1.5, 1.6, 0.9, "faults e\n(circuit-level)", MUTED)
box(2.2, 1.5, 1.5, 0.9, "syndrome\ns = He", MUTED)
box(4.3, 2.35, 1.8, 0.85, "Guard: is s made\nby $\\leq t$ faults?", AQUA, "#e9f8f4")
box(4.3, 0.55, 1.8, 0.85, "neural decoder\n(e.g. GNN)", ORANGE, "#fef0e8")
box(7.0, 1.5, 1.4, 0.9, "logical\nprediction", MUTED)
arrow(1.7, 1.95, 2.2, 1.95)
arrow(3.7, 2.1, 4.3, 2.75)
arrow(6.1, 2.75, 7.0, 2.1, AQUA); ax.text(6.35, 2.7, "yes: table", color=AQUA, fontsize=7.5)
arrow(5.2, 2.35, 5.2, 1.4, MUTED); ax.text(5.28, 1.82, "no", color=MUTED, fontsize=7.5)
arrow(6.1, 0.95, 7.0, 1.75, ORANGE)
box(0.1, -0.8, 6.0, 0.75, "Certify: try every fault set e with $|e|\\leq w$.   Attack: search for a bad e.\nA failure is any e where the prediction differs from Le.", BLUE, "#eaf2fc")
arrow(1.0, -0.05, 1.0, 1.5, BLUE, "--")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"figures/fig1_pipeline.{ext}", dpi=200)

# ---------- Fig 3 ----------
d = 5
c = surface_code_circuit(d, 0.004)
fm = fault_model(c)
co = c.get_detector_coordinates()
a, b = json.load(open(ROOT / "results/floor_lange_d5.json"))["pairs"][0]
xyz = np.array([co[i] for i in range(fm.H.shape[0])])
ts = sorted({int(x) for x in xyz[:, 2]})
da, db = set(np.flatnonzero(fm.H[:, a])), set(np.flatnonzero(fm.H[:, b]))
show = [t for t in ts if any(xyz[i, 2] == t for i in da | db)]
fig, axs = plt.subplots(1, len(show), figsize=(2.2 * len(show), 2.4), sharey=True)
for ax, t in zip(np.atleast_1d(axs), show):
    sl = np.flatnonzero(xyz[:, 2] == t)
    ax.scatter(xyz[sl, 0], xyz[sl, 1], s=40, facecolors="white", edgecolors="#bbbbbb", lw=1)
    for S, col, mk, lab in [(da - db, BLUE, "o", f"fault {a}"), (db - da, ORANGE, "s", f"fault {b}")]:
        idx = [i for i in S if xyz[i, 2] == t]
        if idx:
            ax.scatter(xyz[idx, 0], xyz[idx, 1], s=90, c=col, marker=mk, edgecolors="white", lw=1.5,
                       label=lab, zorder=3)
    idx = [i for i in da & db if xyz[i, 2] == t]
    if idx:
        ax.scatter(xyz[idx, 0], xyz[idx, 1], s=110, facecolors="none", edgecolors=INK, lw=1.8, marker="D",
                   label="flipped by both (does not fire)", zorder=3)
    ax.set_title(f"round {t}")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#dddddd")
h, l_ = [], []
for ax in np.atleast_1d(axs):
    hh, ll = ax.get_legend_handles_labels()
    for x, y in zip(hh, ll):
        if y not in l_:
            h.append(x); l_.append(y)
fig.legend(h, l_, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.1, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"figures/fig3_failing_pair.{ext}", dpi=200)
shared = sorted(da & db)
print("pair", a, b, "shared detectors", shared, "L", int(fm.L[0, a] ^ fm.L[0, b]))
