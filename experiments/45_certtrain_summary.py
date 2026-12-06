"""Summary of certified vs attack-only training (40_certified_train.py), phase 3.

Reads results/certtrain/d{d}_{arm}_s{seed}/log.json. Per (d, arm): seeds, failing singles+pairs per round
(mean, min, max over seeds; a seed that stopped earlier contributes its final value to later rounds, marked
in the JSON as 'carried'), rounds trained, stop reason, final certificate (failing singles, pairs; d_eff),
wall time, and held-out LER (seed 777 shots, same shots for every model) with 95% Wilson intervals, plus
the paired change vs the original (discordant counts summed over seeds and a two-sided exact McNemar test
per seed). Output: results/certtrain_summary.json, draft/shared/certtrain_table.tex.
"""
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), c + h


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


out = {}
for d in (5, 7):
    for arm in ("certified", "attack", "certified_min8", "attack_min8", "plain"):
        runs = []
        for f in sorted((ROOT / "results/certtrain").glob(f"d{d}_{arm}_s*/log.json")):
            lg = json.load(open(f))
            if not lg.get("done"):
                continue
            runs.append((int(f.parent.name.split("_s")[-1]), lg))
        if not runs:
            continue
        R = max(len(lg["rounds"]) for _, lg in runs)
        per_round = []
        for r in range(R):
            v = [lg["rounds"][min(r, len(lg["rounds"]) - 1)] for _, lg in runs]
            f = [x["cert_fail_w1"] + x["cert_fail_w2"] for x in v]
            per_round.append({"round": r, "fail_mean": float(np.mean(f)), "fail_min": int(min(f)), "fail_max": int(max(f)),
                              "per_seed": f, "carried": [r >= len(lg["rounds"]) for _, lg in runs]})
        seeds = []
        for s, lg in runs:
            last = lg["rounds"][-1]
            fails = last["cert_fail_w1"] + last["cert_fail_w2"]
            deff = 1 if last["cert_fail_w1"] else (2 if last["cert_fail_w2"] else 3)
            row = {"seed": s, "rounds": lg["rounds_trained"], "stop": lg["stop_reason"], "final_fail_w1": last["cert_fail_w1"],
                   "final_fail_w2": last["cert_fail_w2"], "deff_certified_lower": deff if fails else ">=3",
                   "per_round_fail": [x["cert_fail_w1"] + x["cert_fail_w2"] for x in lg["rounds"]],
                   "wall_min": lg["rounds"][-1]["wall_sec"] / 60, "wall_min_incl_eval": lg["wall_sec_total"] / 60, "train_min": lg["train_sec"] / 60, "enum_min": lg["enum_sec"] / 60,
                   "attack_min": lg.get("attack_sec", 0) / 60, "hard_final": len(lg["hard"]), "ler": {}}
            if arm.startswith("attack"):
                row["attack_found_per_round"] = [x.get("attack_found") for x in lg["rounds"]]
                row["shipped_broken"] = fails > 0
            for p, e in lg["ler"].items():
                n = e["shots"]
                row["ler"][p] = {"shots": n, "orig_fail": e["orig_fail"], "ft_fail": e["ft_fail"],
                                 "orig_ci": wilson(e["orig_fail"], n), "ft_ci": wilson(e["ft_fail"], n),
                                 "orig_only": e["orig_only"], "ft_only": e["ft_only"],
                                 "mcnemar_p": mcnemar(e["orig_only"], e["ft_only"])}
            seeds.append(row)
        ler = {}
        for p in seeds[0]["ler"]:
            ft = [x["ler"][p]["ft_fail"] for x in seeds]
            n = seeds[0]["ler"][p]["shots"]
            ler[p] = {"shots": n, "orig_fail": seeds[0]["ler"][p]["orig_fail"], "orig_ci": seeds[0]["ler"][p]["orig_ci"],
                      "ft_fail_mean": float(np.mean(ft)), "ft_fail_min": int(min(ft)), "ft_fail_max": int(max(ft)),
                      "ft_ci_min_lo": min(x["ler"][p]["ft_ci"][0] for x in seeds),
                      "ft_ci_max_hi": max(x["ler"][p]["ft_ci"][1] for x in seeds),
                      "min_mcnemar_p": min(x["ler"][p]["mcnemar_p"] for x in seeds)}
        out[f"d{d}_{arm}"] = {"n_seeds": len(seeds), "seeds": seeds, "per_round": per_round, "ler": ler,
                              "rounds_mean": float(np.mean([x["rounds"] for x in seeds])),
                              "rounds_range": [min(x["rounds"] for x in seeds), max(x["rounds"] for x in seeds)],
                              "wall_min_mean": float(np.mean([x["wall_min"] for x in seeds])),
                              "wall_min_range": [min(x["wall_min"] for x in seeds), max(x["wall_min"] for x in seeds)],
                              "certified_seeds": sum(x["final_fail_w1"] + x["final_fail_w2"] == 0 for x in seeds)}
json.dump(out, open(ROOT / "results/certtrain_summary.json", "w"), indent=1)
for k, v in out.items():
    print(k, "seeds", v["n_seeds"], "certified", v["certified_seeds"], "rounds", v["rounds_range"], "wall", v["wall_min_range"])
    print("  per round mean/min/max:", [(x["fail_mean"], x["fail_min"], x["fail_max"]) for x in v["per_round"]])
    for s in v["seeds"]:
        print("  seed", s["seed"], s["per_round_fail"], s["stop"], s.get("attack_found_per_round"))
    for p, e in v["ler"].items():
        print("  LER", p, e)

# ---- LaTeX table ----
ORIG = {}
L = [r"\begin{tabular}{llcccccccc}", r"\toprule",
     r"& & & & & & \multicolumn{4}{c}{Held-out failures, mean [range] over seeds} \\",
     r"\cmidrule(lr){7-10}",
     r"$d$ & Training & Seeds & Certified & Rounds & Min & $10^{-3}$ & $2\times10^{-3}$ & $3\times10^{-3}$ & $4\times10^{-3}$ \\",
     r"\midrule"]
for d in (5, 7):
    k0 = next((k for k in (f"d{d}_certified", f"d{d}_attack") if k in out), None)
    if k0 is None:
        continue
    L.append(f"{d} & released & & no & & & " + " & ".join(f"{out[k0]['ler'][p]['orig_fail']:,}".replace(",", "{,}")
                                                           for p in sorted(out[k0]['ler'], key=float)) + r" \\")
    for k, name in ((f"d{d}_attack", "attack-only"), (f"d{d}_certified", "certified"), (f"d{d}_certified_min8", "certified, $\\geq$8 rounds"),
                      (f"d{d}_attack_min8", "attack-only, $\\geq$8 rounds"), (f"d{d}_plain", "plain fine-tuning")):
        if k not in out:
            continue
        v = out[k]
        cells = []
        for p in sorted(v["ler"], key=float):
            e = v["ler"][p]
            f = lambda x: f"{x:,}".replace(",", "{,}")
            cells.append(f"{f(round(e['ft_fail_mean']))} [{f(e['ft_fail_min'])}, {f(e['ft_fail_max'])}]" if v["n_seeds"] > 1 else f(e["ft_fail_min"]))
        L.append(f"{d} & {name} & {v['n_seeds']} & {v['certified_seeds']} of {v['n_seeds']} & {v['rounds_range'][0]}" + (f"--{v['rounds_range'][1]}" if v['rounds_range'][1] != v['rounds_range'][0] else "") + " & "
                 f"{v['wall_min_range'][0]:.0f}--{v['wall_min_range'][1]:.0f} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/certtrain_table.tex", "w").write("\n".join(L) + "\n")
