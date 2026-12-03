"""Fig 4: attack recall vs decoder calls, Lange GNN d=5, against the 27 certified failing pairs.
Counts parsed from logs/attack_lange_d5.log (3 trials per budget)."""
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from figv3_style import DEC, INK, MUTED, ROOT, WIDE, save

log = open(ROOT / "logs/attack_lange_d5.log").read()
res = {}
for b, kind, xs, tot in re.findall(r"budget\s+(\d+): (random|anneal) true failures found \[([\d, ]+)\] of (\d+)", log):
    res.setdefault(kind, {})[int(b)] = [int(v) for v in xs.split(",")]
    TOT = int(tot)
EXH = 1_405_326
fig, ax = plt.subplots(figsize=(WIDE, 2.4), layout="constrained")
for kind, lab, col, mk in [("anneal", "annealing attack", DEC["Anneal"], "s"), ("random", "random search", DEC["Random"], "o")]:
    B = np.array(sorted(res[kind])); arr = np.array([res[kind][b] for b in B]) / TOT
    m = arr.mean(1)
    ax.fill_between(B, arr.min(1), arr.max(1), color=col, alpha=0.15, lw=0)
    ax.errorbar(B, m, yerr=[m - arr.min(1), arr.max(1) - m], fmt="-", color=col, marker=mk, ms=4, mec="white",
                mew=0.5, capsize=2, elinewidth=0.7, capthick=0.7, label=lab, zorder=3)
    lo, hi = min(res[kind][B[-1]]), max(res[kind][B[-1]])
    ax.text(B[-1] * 1.12, m[-1], (f"{lo}" if lo == hi else f"{lo} to {hi}") + f" of {TOT}", va="center",
            ha="left", fontsize=7, color=col)
ax.axvline(EXH, color=INK, ls=(0, (1.2, 1.6)), lw=0.9)
ax.text(EXH / 1.08, 0.04, f"exhaustive:\n{EXH/1e6:.1f}M calls,\nall {TOT} found", ha="right", va="bottom", fontsize=7, color=INK)
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([2e4, 5e4, 1e5, 2e5, 5e5, 1e6]))
ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1e3:g}k" if v < 1e6 else f"{v/1e6:g}M"))
ax.set_xlim(1.5e4, 1.8e6); ax.set_ylim(-0.03, 1.02)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("decoder calls (budget)"); ax.set_ylabel(f"failing pairs found (of {TOT})")
ax.legend(loc="upper left")
save(fig, "fig4_attack")
