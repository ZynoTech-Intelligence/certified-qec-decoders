"""Fig 6: sampled LER with vs without guard (same shots for both).
NVIDIA d=5: results/nvidia_guard_cost_d5.json; Lange d=5/7: results/floor_lange_d{5,7}.json."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from figv3_style import DEC, FULL, INK, MUTED, ROOT, panel, save

R = ROOT / "results"
nv = json.load(open(R / "nvidia_guard_cost_d5.json"))
l5 = json.load(open(R / "floor_lange_d5.json"))["rows"]
l7 = json.load(open(R / "floor_lange_d7.json"))["rows"]
series_a = [(k, DEC[c], "o", [(r["p"], r[k], r[k + "+guard"], r["shots"]) for r in nv])
            for k, c in [("PyMatching", "MWPM"), ("Fast", "Fast"), ("Accurate", "Accurate")]]
series_b = [("GNN, d = 5", DEC["Lange"], "s", [(r["p"], r["gnn"], r["guarded"], r["shots"]) for r in l5]),
            ("GNN, d = 7", "#9C4A1C", "D", [(r["p"], r["gnn"], r["guarded"], r["shots"]) for r in l7])]


def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.3), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
for ax, series, title in [(axs[0], series_a, "NVIDIA noise, d = 5"), (axs[1], series_b, "Lange GNN (uniform noise)")]:
    for lab, col, mk, pts in series:
        p, a, g, n = (np.array(v, float) for v in zip(*pts))
        lo, hi = wilson(a * n, n)
        ax.errorbar(p, a, yerr=[a - lo, hi - a], fmt="-", color=col, marker=mk, ms=3.6, mec="white", mew=0.5,
                    elinewidth=0.7, capsize=1.8, capthick=0.6, label=lab, zorder=3)
        ax.plot(p, g, "none", marker="o", ms=7.5, mfc="none", mec=DEC["Guarded"], mew=0.9, zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ps = sorted({x[0] for _, _, _, pts in series for x in pts})
    ax.xaxis.set_major_locator(FixedLocator(ps)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v*1e3:g}" for v in ps]))
    ax.set_xlim(ps[0] / 1.2, ps[-1] * 1.2)
    ax.set_xlabel(r"physical error rate p ($\times10^{-3}$)")
    ax.set_title(title, pad=3)
    h, l_ = ax.get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="o", ms=7.5, mfc="none", mec=DEC["Guarded"], mew=0.9)); l_.append("+ guard")
    ax.legend(h, l_, loc="upper left", handlelength=1.4, borderaxespad=0.2)
axs[0].set_ylabel("logical error rate (sampled)")

# (c) relative change of the sampled LER caused by the guard
ax = axs[2]
allser = [(lab, col, mk, pts) for lab, col, mk, pts in series_a] + series_b
k = 0
for lab, col, mk, pts in allser:
    p, a, g, n = (np.array(v, float) for v in zip(*pts))
    rel = 100 * (g - a) / a
    jit = np.exp((k - 2) * 0.035)
    ax.plot(p * jit, rel, "none", marker=mk, ms=4, mfc=col, mec="white", mew=0.4, label=lab, zorder=3)
    k += 1
ax.axhline(0, color=INK, lw=0.7, zorder=2)
ax.set_xscale("log")
ps = sorted({x[0] for *_, pts in allser for x in pts})
ax.xaxis.set_major_locator(FixedLocator(ps)); ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FixedFormatter([f"{v*1e3:g}" for v in ps]))
ax.set_xlim(ps[0] / 1.25, ps[-1] * 1.25); ax.set_ylim(-1.75, 1.75); ax.set_yticks([-1.5, -1, -0.5, 0, 0.5])
ax.set_xlabel(r"physical error rate p ($\times10^{-3}$)")
ax.set_ylabel("change from guard (%)")
ax.set_title("guarded vs plain", pad=3)
ax.legend(loc="upper left", ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.2)
for a_, l in zip(axs, "abc"):
    panel(a_, l, x=-0.2)
save(fig, "fig6_guard_cost")
rel = max(abs(r[k + "+guard"] - r[k]) / r[k] for r in nv for k in ("PyMatching", "Fast", "Accurate"))
print("max rel", rel)
