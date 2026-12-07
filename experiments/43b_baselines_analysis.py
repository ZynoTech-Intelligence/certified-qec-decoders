"""Recall vs budget of all attacks on Lange's d=5 GNN (27 failing pairs), with 95% intervals over 10 seeds.

Inputs: results/attack_eval.json (random, anneal, greedy, expand; 33_attack_eval.py) and
results/attack_baselines.json (relax, rlseq, cem; 43_attack_baselines.py). Interval: percentile bootstrap of
the mean over seeds (10,000 resamples). Output: results/attack_baselines_summary.json,
draft/shared/baselines_table.tex, figures/fig10_recall_budget.pdf.
"""
import json
from pathlib import Path

import numpy as np

from figv3_style import DEC, OUT, plt  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
A = json.load(open(ROOT / "results/attack_eval_summary.json"))["recall"]["lange_d5"]
Bs = json.load(open(ROOT / "results/attack_baselines.json"))
BUD = [20000, 100000, 400000]
data = {m: {b: A[m][str(b)] for b in BUD} for m in ("random", "anneal", "greedy", "expand")}
for m in ("relax", "rlseq", "cem"):
    data[m] = {b: [Bs[f"{m}|{b}|{s}"]["recall"] for s in range(10)] for b in BUD}
rng = np.random.default_rng(0)
out = {}
for m, v in data.items():
    out[m] = {}
    for b in BUD:
        x = np.array(v[b], float)
        bs = rng.choice(x, (10000, len(x))).mean(1)
        out[m][b] = {"mean": float(x.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                     "min": int(x.min()), "max": int(x.max()), "n": len(x)}
json.dump(out, open(ROOT / "results/attack_baselines_summary.json", "w"), indent=1)
NAMES = {"random": "Random search", "anneal": "Annealing (margin)", "greedy": "Greedy (margin)",
         "expand": "Cluster expansion", "relax": "Relaxation (score-function)", "rlseq": "Sequential policy gradient",
         "cem": "Cross-entropy method"}
L = [r"\begin{tabular}{lccc}", r"\toprule", r"Method & $2\times10^4$ & $10^5$ & $4\times10^5$ calls \\", r"\midrule"]
for m in NAMES:
    L.append(NAMES[m] + " & " + " & ".join(f"{out[m][b]['mean']:.1f} [{out[m][b]['lo']:.1f}, {out[m][b]['hi']:.1f}]"
                                           for b in BUD) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/baselines_table.tex", "w").write("\n".join(L) + "\n")
fig, ax = plt.subplots(figsize=(3.25, 2.3))
cols = {"random": "#8A8F98", "anneal": "#D9692A", "greedy": "#E9A66B", "expand": "#3B6FB6", "relax": "#2A9D78",
        "rlseq": "#7B5EA7", "cem": "#C44E7A"}
for m in NAMES:
    y = [out[m][b]["mean"] / 27 for b in BUD]
    lo = [out[m][b]["lo"] / 27 for b in BUD]
    hi = [out[m][b]["hi"] / 27 for b in BUD]
    ax.plot(BUD, y, "o-", ms=3, lw=1.1, color=cols[m], label=NAMES[m])
    ax.fill_between(BUD, lo, hi, color=cols[m], alpha=0.15, lw=0)
ax.set_xscale("log"); ax.set_ylim(0, 1); from matplotlib.ticker import NullFormatter, LogLocator; ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks([2e4, 1e5, 4e5]); ax.set_xticklabels([r"$2\times10^4$", r"$10^5$", r"$4\times10^5$"])
ax.set_xlabel("decoder calls (all pairs: 1.4M)"); ax.set_ylabel("recall of the 27 failing pairs")
ax.legend(frameon=False, fontsize=6, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig10_recall_budget.pdf"); fig.savefig(OUT / "fig10_recall_budget.png", dpi=200)
for m in NAMES:
    print(m, {b: (round(out[m][b]["mean"], 1), round(out[m][b]["lo"], 1), round(out[m][b]["hi"], 1)) for b in BUD})
