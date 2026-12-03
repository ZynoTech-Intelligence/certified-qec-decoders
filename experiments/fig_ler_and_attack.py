"""Paper figures: (a) LER vs p, d=5 and d=7 (small multiples, shared y); (b) attack recall vs budget."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = {"MWPM": "#257de0", "GNN": "#f47230", "GNN+guard": "#00b894"}
LBL = {"MWPM": "Matching (MWPM)", "GNN": "Lange GNN", "GNN+guard": "Lange GNN + guard"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})

cur = json.load(open(ROOT / "results/ler_curves_final.json"))
fig, axs = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
for ax, d in zip(axs, ("5", "7")):
    rows = cur[d]["rows"]
    p = [r["p"] for r in rows]
    for k, ls, mk in [("MWPM", "-", "o"), ("GNN", "-", "s"), ("GNN+guard", "--", "^")]:
        ax.loglog(p, [r[k] for r in rows], ls, color=C[k], lw=2, marker=mk, ms=4, label=LBL[k])
        ax.fill_between(p, [r[k + "_lo"] for r in rows], [r[k + "_hi"] for r in rows], color=C[k], alpha=0.15, lw=0)
    ax.loglog(p, [r["floor"] for r in rows], ":", color="#666666", lw=1.5, label="Term from failing pairs (exact)")
    ax.set_title(f"d = {d}")
    ax.set_xlabel("physical error rate p")
axs[0].set_ylabel("logical error rate")
axs[0].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"figures/fig4_ler_vs_p.{ext}", dpi=200)

# attack recall, d=5 Lange, 27 true failing pairs (logs/attack_lange_d5.log)
B = [20_000, 100_000, 400_000]
rnd = [[0, 0, 0], [3, 5, 1], [7, 9, 10]]
ann = [[2, 1, 1], [5, 6, 5], [22, 22, 22]]
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for name, data, col, mk in [("Random search", rnd, "#257de0", "o"), ("Annealing", ann, "#f47230", "s")]:
    m = [sum(x) / 3 / 27 for x in data]
    lo = [min(x) / 27 for x in data]
    hi = [max(x) / 27 for x in data]
    ax.semilogx(B, m, "-", color=col, lw=2, marker=mk, ms=5, label=name)
    ax.fill_between(B, lo, hi, color=col, alpha=0.15, lw=0)
ax.axvline(1_405_326, color="#666666", ls=":", lw=1.5)
ax.text(1_300_000, 0.5, "exhaustive\n(1.4M calls)", ha="right", fontsize=7.5, color="#444444")
ax.set_xlabel("decoder calls")
ax.set_ylabel("fraction of true failures found")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"figures/fig5_attack_recall.{ext}", dpi=200)
print("ok")
