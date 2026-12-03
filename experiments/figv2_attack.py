"""Fig 4: attack recall vs decoder calls, Lange GNN d=5, 27 certified failing pairs.
Counts copied from logs/attack_lange_d5.log (3 trials per budget)."""
import re

import matplotlib.pyplot as plt
import numpy as np

from figv2_style import ATTACK, COL1, FLOOR, INK, ROOT, save

log = open(ROOT / "logs/attack_lange_d5.log").read()
res = {}
for b, kind, xs, tot in re.findall(r"budget\s+(\d+): (random|anneal) true failures found \[([\d, ]+)\] of (\d+)", log):
    res.setdefault(kind, {})[int(b)] = [int(v) / int(tot) for v in xs.split(",")]
EXH = 1_405_326
fig, ax = plt.subplots(figsize=(COL1, 2.4))
for kind, lab, col, mk in [("random", "random search", FLOOR, "o"), ("anneal", "annealing attack", ATTACK, "s")]:
    B = sorted(res[kind]); arr = np.array([res[kind][b] for b in B])
    ax.fill_between(B, arr.min(1), arr.max(1), color=col, alpha=0.2, lw=0)
    ax.semilogx(B, arr.mean(1), "-", color=col, marker=mk, ms=5.5, mec="white", mew=0.8, label=lab, zorder=3)
    for b, v in zip(B, arr):
        ax.scatter([b] * len(v), v, s=9, color=col, alpha=0.6, zorder=2, lw=0)
ax.axvline(EXH, color=INK, ls=":", lw=1.3)
ax.axhline(1, color="#bbb", lw=0.8)
ax.text(EXH / 1.12, 0.55, "exhaustive\n1.4M calls\nfinds all 27", ha="right", va="center", fontsize=7.5, color=INK)
ax.set_xlim(1.2e4, 2.2e6); ax.set_ylim(-0.03, 1.05)
ax.set_xlabel("decoder calls"); ax.set_ylabel("recall of true failing pairs")
ax.legend(frameon=False, loc="upper left")
save(fig, "fig4_attack")
