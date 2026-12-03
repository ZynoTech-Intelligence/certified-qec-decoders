"""Fig 1: pipeline overview. Inset uses results/ler_curves_final.json (d=7, Lange GNN plain vs guarded)."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from figv2_style import ATTACK, COL2, DEC, INK, LIGHT, MUTED, ROOT, save

fig = plt.figure(figsize=(COL2, 2.55))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 27); ax.set_ylim(0, 10.2); ax.axis("off")
CERT = DEC["MWPM"]


def box(x, y, w, h, col, fill, title, sub=None, tsz=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.55", lw=1.6, ec=col, fc=fill, zorder=1))
    ax.text(x + w / 2, y + h - 0.55, title, ha="center", va="top", fontsize=tsz, fontweight="bold", color=col, zorder=4)
    if sub:
        ax.text(x + w / 2, y + 0.4, sub, ha="center", va="bottom", fontsize=7.6, color=INK, zorder=4, linespacing=1.15)


def arrow(p, q, col=MUTED, ls="-", rad=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=lw, color=col, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=0, shrinkB=0))


# 1. syndrome on lattice
box(0.2, 4.6, 4.6, 5.3, MUTED, "#f5f6fa", "syndrome s")
gx, gy = np.linspace(1.1, 3.9, 5), np.linspace(5.6, 8.4, 5)
for v in gy:
    ax.plot([gx[0], gx[-1]], [v, v], color="#c9ccd6", lw=0.8, zorder=2)
for u in gx:
    ax.plot([u, u], [gy[0], gy[-1]], color="#c9ccd6", lw=0.8, zorder=2)
lit = {(1, 1), (2, 1), (3, 3)}
for i in range(4):
    for j in range(4):
        cx, cy = (gx[i] + gx[i + 1]) / 2, (gy[j] + gy[j + 1]) / 2
        on = (i, j) in lit
        ax.add_patch(Circle((cx, cy), 0.24 if on else 0.13, fc="#E0407B" if on else "white",
                            ec="#E0407B" if on else "#9ca3af", lw=0.9, zorder=3))
ax.text(2.5, 4.85, "lit = fired detector", ha="center", va="bottom", fontsize=7.6, color=INK)

# 2. neural decoder
box(6.0, 4.6, 4.6, 5.3, DEC["Lange"], LIGHT["Lange"], "neural decoder", "GNN or CNN + matching\npredicts flip?")
layers = [(6.9, [7.6, 8.4]), (8.3, [7.2, 8.0, 8.8]), (9.7, [8.0])]
for (x1, ys1), (x2, ys2) in zip(layers, layers[1:]):
    for y1 in ys1:
        for y2 in ys2:
            ax.plot([x1, x2], [y1 - 1.0, y2 - 1.0], color=DEC["Lange"], lw=0.6, alpha=0.5, zorder=2)
for x, ys in layers:
    for y in ys:
        ax.add_patch(Circle((x, y - 1.0), 0.24, fc="white", ec=DEC["Lange"], lw=1.2, zorder=3))
arrow((4.8, 7.25), (6.0, 7.25))

# 3. guard
box(11.8, 4.6, 4.8, 5.3, DEC["Guarded"], LIGHT["Guarded"], "guard", "table of syndromes\nof $\\leq t$ faults;\noverrides network")
for r in range(3):
    for k in range(2):
        ax.add_patch(Rectangle((12.9 + k * 1.3, 7.75 - r * 0.5), 1.3, 0.5, fc="white", ec=DEC["Guarded"], lw=0.8, zorder=3))
arrow((10.6, 7.25), (11.8, 7.25))

# 4. output
box(17.8, 4.6, 3.3, 5.3, INK, "white", "output", "correct for\nevery $\\leq t$\nfault set")
ax.text(19.45, 7.35, "✓", ha="center", va="center", fontsize=20, color=DEC["Guarded"], fontweight="bold")
arrow((16.6, 7.25), (17.8, 7.25))

# audit row
box(2.6, 0.25, 6.6, 3.5, CERT, LIGHT["Certify"], "Certify", "enumerate every fault set\n$|e|\\leq w$: exact count", tsz=8.5)
box(10.0, 0.25, 6.6, 3.5, ATTACK, LIGHT["Attack"], "Attack", "annealing search\nfor a failing e", tsz=8.5)
for k in range(6):
    for j in range(2):
        ax.add_patch(Rectangle((2.95 + k * 0.28, 2.6 - j * 0.28), 0.24, 0.24, fc=CERT if (k + j) % 4 == 0 else "white",
                               ec=CERT, lw=0.5, zorder=3))
tt = np.linspace(0, 1, 60)
ax.plot(14.3 + 1.9 * tt, 2.3 + 0.45 * np.sin(14 * tt) * (1 - tt) - 0.4 * tt, color=ATTACK, lw=1.3, zorder=3)
ax.plot(14.3 + 1.9, 2.3 - 0.4, "o", ms=4, color="#c62828", zorder=4)
arrow((7.6, 4.6), (6.6, 3.75), CERT, "--", lw=1.3)
arrow((9.6, 4.6), (12.0, 3.75), ATTACK, "--", lw=1.3)
ax.text(8.45, 4.2, "audit", ha="center", fontsize=7.6, color=MUTED, style="italic")
ax.text(17.4, 1.2, "certified with\nguard: 0 failures", ha="left", fontsize=7.6, color=CERT, fontweight="bold")

# inset: LER vs p, d=7
cur = json.load(open(ROOT / "results/ler_curves_final.json"))["7"]["rows"]
rows = [r for r in cur if r["p"] <= 1e-4]
p = np.array([r["p"] for r in rows])
ia = fig.add_axes([0.85, 0.2, 0.145, 0.68])
ia.loglog(p, [r["GNN"] for r in rows], "-", color=DEC["Lange"], marker="s", ms=3.5, lw=1.6)
ia.loglog(p, [r["GNN+guard"] for r in rows], "--", color=DEC["Guarded"], marker="^", ms=3.5, lw=1.6)
s_plain = np.polyfit(np.log(p[:2]), np.log([r["GNN"] for r in rows[:2]]), 1)[0]
s_g = np.polyfit(np.log(p[:2]), np.log([r["GNN+guard"] for r in rows[:2]]), 1)[0]
ia.text(1.1e-5, 1.5e-9, f"plain\nslope {s_plain:.1f}", color=DEC["Lange"], fontsize=7.5, fontweight="bold")
ia.text(3.5e-5, 3e-13, f"guarded\nslope {s_g:.1f}", color=DEC["Guarded"], fontsize=7.5, fontweight="bold")
ia.set_title("LER, d = 7", fontsize=8, pad=3)
ia.set_xlabel("p", fontsize=8, labelpad=1); ia.tick_params(labelsize=7, pad=1)
ia.set_ylim(5e-14, 3e-8)
ia.minorticks_off(); ia.set_xticks([1e-5, 1e-4]); ia.set_yticks([1e-13, 1e-11, 1e-9])
save(fig, "fig1_overview")
print("slopes", s_plain, s_g)
