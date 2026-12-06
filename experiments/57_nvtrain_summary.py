"""Summary of certified / plain fine-tuning of NVIDIA's d=5 pre-decoders (52_nvidia_certtrain.py), phase 4.
Reads results/nvtrain/{model}_{arm}_s{seed}/log.json (the _pilot run is excluded). Per run: failing pairs per
round (fp32 certificate), final fp16 re-certificate, rounds, wall time, held-out failures vs the released
network on the same shots with a two-sided exact McNemar test, Holm-corrected over all tests.
Output: results/nvtrain_summary.json and draft/shared/nvtrain_table.tex.
"""
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


runs = {}
for f in sorted((ROOT / "results/nvtrain").glob("*/log.json")):
    name = f.parent.name
    lg = json.load(open(f))
    if "pilot" in name or not lg.get("done"):
        continue
    r = {"rounds": lg["rounds_trained"], "stop": lg["stop_reason"],
         "fail_per_round_fp32": [x["cert_fail_w1"] + x["cert_fail_w2"] for x in lg["rounds"]],
         "fp16_final_fail": lg["fp16_cert"]["cert_fail_w1"] + lg["fp16_cert"]["cert_fail_w2"],
         "wall_min": lg["wall_sec_total"] / 60, "ler": {}}
    for p, e in lg["ler"].items():
        r["ler"][p] = dict(e, mcnemar_p=mcnemar(e["orig_only"], e["ft_only"]),
                           rel_change=(e["ft_fail"] - e["orig_fail"]) / e["orig_fail"])
    runs[name] = r
tests = [(n, p) for n, r in runs.items() for p in r["ler"]]
ps = [runs[n]["ler"][p]["mcnemar_p"] for n, p in tests]
order = sorted(range(len(ps)), key=lambda i: ps[i])
run_, adj = 0.0, [0.0] * len(ps)
for i, j in enumerate(order):
    run_ = max(run_, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run_
for (n, p), a in zip(tests, adj):
    runs[n]["ler"][p]["holm_p"] = a
json.dump(runs, open(ROOT / "results/nvtrain_summary.json", "w"), indent=1)
for n, r in runs.items():
    print(n, r["fail_per_round_fp32"], "fp16", r["fp16_final_fail"], r["stop"], f"{r['wall_min']:.0f} min")
    for p, e in r["ler"].items():
        print(f"   {p}: {e['orig_fail']} -> {e['ft_fail']} ({100*e['rel_change']:+.1f}%) p={e['mcnemar_p']:.2g} holm={e['holm_p']:.2g}")

f = lambda x: f"{x:,}".replace(",", "{,}")
NAME = {"fast": "Fast", "accurate": "Accurate"}
L = [r"\begin{tabular}{llccccccc}", r"\toprule",
     r"& & & & & \multicolumn{4}{c}{Held-out failures (released $\to$ trained)} \\", r"\cmidrule(lr){6-9}",
     r"Model & Training & Rounds & Failing pairs & fp16 & $10^{-3}$ & $2\times10^{-3}$ & $3\times10^{-3}$ & $4\times10^{-3}$ \\",
     r"\midrule"]
for n, r in runs.items():
    m, arm, s = n.split("_")
    fr = r["fail_per_round_fp32"]
    cells = []
    for p in sorted(r["ler"], key=float):
        e = r["ler"][p]
        cells.append(f"{f(e['orig_fail'])} $\\to$ {f(e['ft_fail'])}" + ("$^{*}$" if e["holm_p"] < 0.05 else ""))
    L.append(f"{NAME[m]} & {arm} ({s.replace('s', 'seed ')}) & {r['rounds']} & {fr[0]} $\\to$ {fr[-1]} & {r['fp16_final_fail']} & "
             + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/nvtrain_table.tex", "w").write("\n".join(L) + "\n")
