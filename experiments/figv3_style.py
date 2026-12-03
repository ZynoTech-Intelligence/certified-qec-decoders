"""Shared style for v3 paper figures (one-column arXiv, text width 6.5 in). Import first.

Sizes are final print sizes: include with width=\\textwidth (FULL) or the stated width, never scaled,
so that text is 7-9 pt in the paper. Font: Nimbus Sans (Helvetica metrics), matching the TikZ schematics.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FULL, HALF, WIDE = 6.5, 3.2, 3.9  # inches; WIDE = 0.6 textwidth
INK, MUTED, GRID, SPINE = "#222831", "#6b7280", "#e6e7eb", "#4b5563"
# one muted palette for decoders, used in every figure (also in figures/src/palette.tex)
DEC = {
    "MWPM": "#3B6FB6",      # matching / PyMatching: blue
    "Lange": "#D9692A",     # Lange GNN: orange
    "Guarded": "#2A9D78",   # guarded network: green
    "Fast": "#7B5EA7",      # NVIDIA Fast: purple
    "Accurate": "#C44E7A",  # NVIDIA Accurate: rose
    "Random": "#8A8F98",    # random search: grey
    "Anneal": "#D9692A",    # annealing attack
    "Floor": "#4b5563",
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
    "mathtext.bf": "Nimbus Sans:bold",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.titleweight": "normal",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SPINE, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": SPINE, "ytick.color": SPINE, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.3, "lines.markersize": 4, "legend.frameon": False, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.pad_inches": 0.02,
})


def panel(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    print("wrote", OUT / name, fig.get_size_inches())
