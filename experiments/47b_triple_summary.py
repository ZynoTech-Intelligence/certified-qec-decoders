"""Summary of the d=7 triple stage (47_triple_train_d7.py) and of the three d=7 models in the stratified sim.

Per seed and round: failing known triples (of 1,132), annealing finds (w=3, 4e5 calls), failures in the 2e6
training sample, sampled phi_3 on the fixed 3e6 evaluation triples with 95% Wilson interval; pair certificates
at the end; held-out LER with paired McNemar test. Also the GNN/MWPM ratios of the released, pair-certified
and triple-trained models from results/crossover_ci.json (31c / 44b). Output: results/triptrain_summary.json,
draft/shared/triptrain_table.tex.
"""
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


out = {"seeds": {}}
for f in sorted((ROOT / "results/triptrain").glob("d7_s*/log.json")):
    lg = json.load(open(f))
    if not lg.get("done"):
        continue
    s = f.parent.name
    rounds = [{"round": r["round"], "known": r["known_failing"], "anneal": r.get("found", {}).get("anneal"),
               "train_sample_fail": r.get("found", {}).get("random_sample_fail"), "eval_fail": r["eval_fail"],
               "eval_n": r["eval_n"], "phi3_ci": r["phi3_ci"]} for r in lg["rounds"]]
    out["seeds"][s] = {"rounds": rounds, "pair_certs": [(p["fail_w1"], p["fail_w2"]) for p in lg["pair_certs"]],
                       "final_eval": lg["final_eval"], "wall_min": lg["wall_min_total"],
                       "ler": {p: {**e, "mcnemar_p": mcnemar(e["orig_only"], e["ft_only"])} for p, e in lg["ler"].items()}}
ci = json.load(open(ROOT / "results/crossover_ci.json"))
out["ratios"] = {k: {"ratios": v["ratios"], "ratio_ci": v["ratio_ci"], "crossover": v["crossover_point"],
                     "crossover_ci": v["crossover_ci"], "draws_with_crossing": v["draws_with_crossing"]} for k, v in ci.items()}
json.dump(out, open(ROOT / "results/triptrain_summary.json", "w"), indent=1)
NAME = {"results/stratified_d7.json": "released"}
L = [r"\begin{tabular}{lccc}", r"\toprule", r"$d=7$ model & $p=1.5\times10^{-4}$ & $2\times10^{-4}$ & $3\times10^{-4}$ \\", r"\midrule"]
for k, v in sorted(ci.items(), key=lambda kv: ("cert_" in kv[0], "trip_" in kv[0], kv[0])):
    tag = k.split("stratified_d7_cert_")[1][:-5] if "cert_" in k else None
    name = "released" if tag is None else (f"pair-certified ({tag})" if not tag.startswith("trip_") else f"pair-certified + triple stage ({tag[5:]})")
    cells = [f"{v['ratios'][p]:.2f} [{v['ratio_ci'][p][0]:.2f}, {v['ratio_ci'][p][1]:.2f}]" for p in ("0.00015", "0.0002", "0.0003")]
    L.append(name + " & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/payoff_table.tex", "w").write("\n".join(L) + "\n")
for s, v in out["seeds"].items():
    print(s, [(r["round"], r["known"], r["anneal"], r["train_sample_fail"], r["eval_fail"]) for r in v["rounds"]], v["pair_certs"], v["final_eval"], round(v["wall_min"]))
    print("  LER", {p: (e["orig_fail"], e["ft_fail"], round(e["mcnemar_p"], 3)) for p, e in v["ler"].items()})
print(open(ROOT.parent / "draft/shared/payoff_table.tex").read())
