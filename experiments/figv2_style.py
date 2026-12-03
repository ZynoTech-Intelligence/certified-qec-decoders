"""Shared style for v2 paper figures (ICML two-column). Import first."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "v2"
OUT.mkdir(parents=True, exist_ok=True)

COL1, COL2 = 3.25, 6.75  # inches
INK, MUTED, GRID, FLOOR = "#1f2430", "#6b7280", "#e8e8ee", "#4b5563"
# one palette for decoders, used everywhere
DEC = {
    "MWPM": "#2E6FDB",          # matching (also PyMatching)
    "Lange": "#F07A2E",         # Lange GNN
    "Guarded": "#10A37F",       # guarded GNN
    "Fast": "#8E5BD6",          # NVIDIA Fast
    "Accurate": "#E0407B",      # NVIDIA Accurate
}
LIGHT = {"MWPM": "#E6EEFB", "Lange": "#FDEDE2", "Guarded": "#E0F5EE",
         "Fast": "#EFE7FA", "Accurate": "#FCE6EE", "Certify": "#E6EEFB", "Attack": "#FFF3D6"}
ATTACK = "#E8A317"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9ca3af",
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    print("wrote", OUT / name)
