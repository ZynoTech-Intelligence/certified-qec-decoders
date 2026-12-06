"""Payoff of certified training at d=7: released GNN vs certified GNN vs MWPM (phase 3).

Inputs: results/stratified_d7.json (released GNN, MWPM; 31_stratified_d7.py) and
results/stratified_d7_cert_<tag>.json (certified GNN on the SAME sampled fault sets; 44_*.py).
(1) Measured (direct stratified simulation) at p = 1.5e-4, 2e-4, 3e-4: LER and GNN/MWPM ratio with a paired
    bootstrap (joint GNN/MWPM outcome per stratum, same random numbers for all p because the p share samples),
    via 31c_crossover_ci.py, which also gives the crossover and its interval.
(2) Computed below 1.5e-4 (model prediction, not a measurement): LER(p) = sum_w P(W=w;p) phi_w with the exact
    Poisson-binomial P and phi_w (w=3..10) taken from the stratified samples at p0=2e-4 (first order in p, as
    in 35_ler_curves_v3.py); w<=2 exact (certified model: 0 failing singles and pairs). Strata w>10 are left out
    (their mass is below 1e-3 of every LER at p <= 3e-4, see 35). Gives the ratio on a grid down to 1e-5 and the
    point where it crosses 1.
Output: results/certified_payoff_d7.json
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

tags = sys.argv[1:] or ["s0", "trip_s0", "trip_s1"]
files = ["results/stratified_d7.json"] + [f"results/stratified_d7_cert_{t}.json" for t in tags if (ROOT / f"results/stratified_d7_cert_{t}.json").exists()]
subprocess.run([sys.executable, str(ROOT / "experiments/31c_crossover_ci.py")] + files, check=True, cwd=ROOT)
ci = json.load(open(ROOT / "results/crossover_ci.json"))
ORIG_PAIRS = [[38, 839], [39, 839], [92, 1530], [897, 1038], [2728, 5508], [3469, 4354], [3469, 4570], [3470, 3664]]
trip = np.array(json.load(open(ROOT / "results/triples_lange_d7_all.json")))
grid = [1e-5, 2e-5, 3e-5, 5e-5, 7e-5, 1e-4, 1.5e-4, 2e-4, 3e-4]
out = {"measured": {f: ci[f] for f in files}, "computed": {}}
fms = {p: fault_model(surface_code_circuit(7, p)).p for p in grid}
for f in files:
    st = json.load(open(ROOT / f))
    orig = f.endswith("stratified_d7.json")
    tag = None if orig else f.split("stratified_d7_cert_")[1][:-5]
    if orig:
        pairs = ORIG_PAIRS
    elif tag.startswith("trip_"):
        pairs = [x for x in json.load(open(ROOT / f"results/triptrain/d7_{tag[5:]}/log.json"))["pair_certs"][-1]["sets"] if len(x) == 2]
    else:
        pairs = [x for x in json.load(open(ROOT / f"results/certtrain/d7_certified_{tag}/log.json"))["rounds"][-1].get("cert_sets", []) if len(x) == 2]
    phi = {}
    for w, a in st["strata"].items():
        b = a["0.0002"]
        phi[int(w)] = {"GNN": b["GNN"] / b["sw"], "MWPM": b["MWPM"] / b["sw"]}
    rows = []
    for p in grid:
        pr = fms[p]; r = pr / (1 - pr)
        P = np.zeros(len(pr) + 1); P[0] = 1.0
        for i, x in enumerate(pr):
            P[1:i + 2] = P[1:i + 2] * (1 - x) + P[:i + 1] * x
            P[0] *= 1 - x
        E = np.zeros(4); E[0] = 1
        for x in r:
            E[1:] = E[1:] + x * E[:-1]
        g = P[2] * sum(r[a] * r[b] for a, b in pairs) / E[2]
        m = P[2] * sum(r[a] * r[b] for a, b in st["exact12"]["0.0002"]["mwpm_w2_fail_sets"]) / E[2]
        for w, v in phi.items():
            fg = v["GNN"]
            if orig and w == 3:
                fg = max(fg, float(np.sum(r[trip[:, 0]] * r[trip[:, 1]] * r[trip[:, 2]]) / E[3]))
            g += P[w] * fg; m += P[w] * v["MWPM"]
        rows.append({"p": p, "GNN": g, "MWPM": m, "ratio": g / m, "pair_term": P[2] * sum(r[a] * r[b] for a, b in pairs) / E[2],
                     "triple_term": P[3] * phi[3]["GNN"]})
    x = np.log([q["p"] for q in rows]); y = np.log([q["ratio"] for q in rows])
    cross = None
    for i in range(len(x) - 1):
        if (y[i] > 0) != (y[i + 1] > 0):
            cross = float(np.exp(x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1])))
    out["computed"][f] = {"rows": rows, "crossover": cross,
                          "phi3_gnn": phi[3]["GNN"], "phi4_gnn": phi[4]["GNN"], "phi4_mwpm": phi[4]["MWPM"],
                          "fails_w3": st["strata"]["3"]["0.0002"]["n_fail"]["GNN"], "n_w3": st["strata"]["3"]["n"],
                          "fails_w4": st["strata"]["4"]["0.0002"]["n_fail"]["GNN"], "n_w4": st["strata"]["4"]["n"]}
    print(f, "crossover(computed)", cross, [(q["p"], round(q["ratio"], 3)) for q in rows])
json.dump(out, open(ROOT / "results/certified_payoff_d7.json", "w"), indent=1)
