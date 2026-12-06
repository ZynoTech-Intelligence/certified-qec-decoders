"""Fig 2 (v17): exact failing singles+pairs of Lange's GNN: released model, attack-only training, certified
training. Bars: mean over seeds; dots: individual seeds. Data: results/certtrain_summary.json (45_*.py),
results/cert_lange_d{5,7}.json (released models)."""
import json

import numpy as np

from figv3_style import DEC, HALF, INK, MUTED, ROOT, plt, save

R = ROOT / "results"
S = json.load(open(R / "certtrain_summary.json"))
orig = {5: json.load(open(R / "cert_lange_d5.json"))["plain"]["failures"]["2"],
        7: json.load(open(R / "cert_lange_d7.json"))["plain"]["failures"]["2"]}
groups = []
for d in (5, 7):
    groups.append((d, "released", [orig[d]], DEC["Lange"]))
    if f"d{d}_attack" in S:
        groups.append((d, "attack-only\ntraining", [s["final_fail_w1"] + s["final_fail_w2"] for s in S[f"d{d}_attack"]["seeds"]], DEC["Random"]))
    if f"d{d}_certified" in S:
        groups.append((d, "certified\ntraining", [s["final_fail_w1"] + s["final_fail_w2"] for s in S[f"d{d}_certified"]["seeds"]], DEC["Guarded"]))
fig, ax = plt.subplots(figsize=(HALF, 2.3))
x, pos, lab = 0, [], []
prev = None
for d, name, v, c in groups:
    if prev is not None and d != prev:
        x += 0.6
    m = float(np.mean(v))
    ax.bar(x, m, 0.7, color=c, alpha=0.85, zorder=2)
    if len(v) > 1:
        ax.scatter(x + np.linspace(-0.2, 0.2, len(v)), v, s=9, color=INK, zorder=3)
    ax.text(x, max(max(v), m) + 0.8, f"{m:g}" if len(v) == 1 else f"{m:.1f}\n({len(v)} seeds)", ha="center",
            va="bottom", fontsize=6.5, color=INK)
    pos.append(x); lab.append(f"{name}\nd = {d}")
    prev = d; x += 1
ax.set_xticks(pos); ax.set_xticklabels(lab, fontsize=6.5)
ax.set_ylabel("failing sets of $\\leq$2 faults\n(exact, final model)")
ax.set_ylim(0, max(orig.values()) * 1.35)
ax.tick_params(axis="x", length=0)
fig.tight_layout()
save(fig, "fig2_teaser")
