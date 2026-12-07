"""Summaries of 33_attack_eval.py: recall (mean, min, max over 10 seeds) per decoder/method/budget, the
pairs never found, and capture-recapture estimates of the number of failing triples at d=7 from the
independent annealing runs (Lincoln-Petersen and Chapman on run halves, Chao2 incidence estimator over runs).
Writes results/attack_eval_summary.json, draft/shared/attack_table.tex and figures/fig8_attack_eval.{pdf,png}.
"""
import json
from itertools import combinations

import numpy as np

from figv3_style import DEC, FULL, ROOT, panel, save
import matplotlib.pyplot as plt

src = ROOT / "results/attack_eval.json"
st = json.load(open(src if src.exists() else ROOT / "results/attack_eval_ckpt.json"))
S = {"complete": src.exists(), "recall": {}, "capture": {}}
for key, r in st["runs"].items():
    model, meth, B, seed = key.split("|")
    S["recall"].setdefault(model, {}).setdefault(meth, {}).setdefault(B, []).append(r["hit"])
tgt = {"lange_d5": len(st["lange_d5_targets"]), "nvidia_fast": 450, "nvidia_accurate": 281}
summ = {}
for m, d in S["recall"].items():
    for meth, bd in d.items():
        for B, xs in bd.items():
            summ[f"{m}|{meth}|{B}"] = {"mean": float(np.mean(xs)), "min": int(min(xs)), "max": int(max(xs)),
                                      "n_seeds": len(xs), "targets": tgt[m]}
S["summary"] = summ
# pairs never found by annealing at 4e5 (Lange)
hits = [set(map(tuple, r["hits"])) for k, r in st["runs"].items() if k.startswith("lange_d5|anneal|400000")]
if hits:
    allT = set(map(tuple, st["lange_d5_targets"]))
    cnt = {t: sum(t in h for h in hits) for t in allT}
    S["anneal_400k_found_by_k_seeds"] = {str(k): sum(1 for v in cnt.values() if v == k) for k in range(len(hits) + 1)}
    S["anneal_400k_never_found"] = sorted([list(t) for t, v in cnt.items() if v == 0])
# capture-recapture at d=7
runs = [set(map(tuple, v)) for k, v in sorted(st.get("triples_d7", {}).items())]
if len(runs) >= 2:
    U = set().union(*runs)
    m = len(runs)
    Q = {}
    for t in U:
        q = sum(t in r for r in runs)
        Q[q] = Q.get(q, 0) + 1
    f1, f2 = Q.get(1, 0), Q.get(2, 0)
    chao2 = len(U) + ((m - 1) / m) * (f1 * f1 / (2 * f2) if f2 > 0 else f1 * (f1 - 1) / 2)
    h = m // 2
    A, B_ = set().union(*runs[:h]), set().union(*runs[h:])
    M = len(A & B_)
    lp = len(A) * len(B_) / M if M else None
    chap = (len(A) + 1) * (len(B_) + 1) / (M + 1) - 1
    pl = []
    for i, j in combinations(range(m), 2):
        mm = len(runs[i] & runs[j])
        if mm:
            pl.append(len(runs[i]) * len(runs[j]) / mm)
    known = set(map(tuple, json.load(open(ROOT / "results/triples_lange_d7.json"))))
    S["capture"] = {"runs": m, "per_run": [len(r) for r in runs], "union": len(U),
                    "union_with_old_594": len(U | known), "freq": {str(k): v for k, v in sorted(Q.items())},
                    "chao2": chao2, "halves": {"n1": len(A), "n2": len(B_), "m": M, "lincoln_petersen": lp,
                                                "chapman": chap},
                    "pairwise_LP_median": float(np.median(pl)) if pl else None,
                    "pairwise_LP_range": [float(min(pl)), float(max(pl))] if pl else None}
json.dump(S, open(ROOT / "results/attack_eval_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in S.items() if k != "recall"}, indent=1)[:4000])

# table
names = {"random": "random", "anneal": "annealing", "greedy": "greedy local", "expand": "cluster expansion"}
mod = {"lange_d5": "Lange GNN $d=5$", "nvidia_fast": "NVIDIA Fast $d=5$", "nvidia_accurate": "NVIDIA Accurate $d=5$"}
L = [r"\begin{tabular}{llrrr}", r"\toprule",
     r"Decoder (failing pairs) & Search & $2\times10^4$ & $10^5$ & $4\times10^5$ \\", r"\midrule"]
for m in ("lange_d5", "nvidia_fast", "nvidia_accurate"):
    if m not in S["recall"]:
        continue
    first = True
    for meth in ("random", "anneal", "greedy", "expand"):
        if meth not in S["recall"][m]:
            continue
        cells = []
        for B in ("20000", "100000", "400000"):
            s_ = summ.get(f"{m}|{meth}|{B}")
            cells.append("--" if s_ is None else f"{s_['mean']:.1f} ({s_['min']}--{s_['max']})")
        L.append((f"{mod[m]} ({tgt[m]})" if first else "") + f" & {names[meth]} & " + " & ".join(cells) + r" \\")
        first = False
    L.append(r"\midrule")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
open(ROOT.parent / "draft/shared/attack_table.tex", "w").write("\n".join(L) + "\n")

# figure: recall fraction vs budget, three panels
col = {"random": DEC["Random"], "anneal": DEC["Anneal"], "greedy": DEC["MWPM"], "expand": DEC["Guarded"]}
mk = {"random": "o", "anneal": "s", "greedy": "^", "expand": "D"}
fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.2), layout="constrained", sharey=True)
for ax, m, letter in zip(axs, ("lange_d5", "nvidia_fast", "nvidia_accurate"), "abc"):
    for meth in ("random", "anneal", "greedy", "expand"):
        if meth not in S["recall"].get(m, {}):
            continue
        Bs = sorted(int(b) for b in S["recall"][m][meth])
        arr = [np.array(S["recall"][m][meth][str(b)]) / tgt[m] for b in Bs]
        mu = np.array([a.mean() for a in arr]); lo = np.array([a.min() for a in arr]); hi = np.array([a.max() for a in arr])
        ax.fill_between(Bs, lo, hi, color=col[meth], alpha=0.15, lw=0)
        ax.plot(Bs, mu, marker=mk[meth], color=col[meth], ms=3.5, mec="white", mew=0.4, label=names[meth])
    ax.set_xscale("log"); ax.set_title(f"{mod[m].replace('$', '')} ({tgt[m]} pairs)"); from matplotlib.ticker import NullFormatter, LogLocator; ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks([2e4, 1e5, 4e5]); ax.set_xticklabels([r"$2\times10^4$", r"$10^5$", r"$4\times10^5$"])
    ax.set_xlabel("decoder calls")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    panel(ax, letter)
axs[0].set_ylabel("recall (10 seeds)")
axs[0].legend(loc="upper left")
save(fig, "fig8_attack_eval")
