"""Confidence interval on the GNN/MWPM crossover from the stratified direct simulation (phase 3).

The three noise levels p = 1.5e-4, 2e-4, 3e-4 SHARE the same sampled fault sets (31_stratified_d7.py draws at
p0 = 2e-4 and reweights), so their estimates are strongly correlated. The bootstrap here respects that: for
every stratum one multinomial draw of the joint (GNN, MWPM) outcome counts is made with the same random
numbers for all p (common random numbers; the per-p weights differ by < 1e-3). In each of 4,000 draws the
ratio R(p) = LER_GNN / LER_MWPM is formed at the three p and the crossover p* (R = 1) is found by linear
interpolation of log R in log p between the bracketing points. Draws without a crossing inside
[1.5e-4, 3e-4] are counted. The exact w <= 2 terms and the w = 3 known-triple lower bound are as in 31b.
Usage: 31c_crossover_ci.py [stratified json ...] (default: results/stratified_d7.json)
Output: results/crossover_ci.json (one entry per input file).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

ORIG_PAIRS = [[38, 839], [39, 839], [92, 1530], [897, 1038], [2728, 5508], [3469, 4354], [3469, 4570], [3470, 3664]]
NB = 4000
files = sys.argv[1:] or ["results/stratified_d7.json"]
outp = ROOT / "results/crossover_ci.json"
allout = json.load(open(outp)) if outp.exists() else {}
for fn in files:
    st = json.load(open(ROOT / fn))
    orig = fn.endswith("stratified_d7.json")
    if orig:
        gnn_pairs = ORIG_PAIRS
    else:  # exact failing pairs of the fine-tuned model: last certificate of its 40_certified_train.py run
        tag = fn.split("stratified_d7_cert_")[1].split(".json")[0]
        if tag.startswith("trip_"):  # triple-stage model (47_*): its final pair certificate
            pc = json.load(open(ROOT / f"results/triptrain/d7_{tag[5:]}/log.json"))["pair_certs"][-1]
            assert pc["fail_w1"] == 0 and len(pc["sets"]) == pc["fail_w2"]
            gnn_pairs = [x for x in pc["sets"] if len(x) == 2]
        else:
            lg = json.load(open(ROOT / f"results/certtrain/d7_certified_{tag}/log.json"))
            last = lg["rounds"][-1]
            assert last["cert_fail_w1"] == 0 and len(last.get("cert_sets", [])) == last["cert_fail_w2"]
            gnn_pairs = [x for x in last.get("cert_sets", []) if len(x) == 2]
    trip = np.array(json.load(open(ROOT / "results/triples_lange_d7_all.json"))) if orig else None
    ps = sorted(st["exact12"], key=float)
    point, boot = {}, {}
    for ps_ in ps:
        p = float(ps_)
        pr = fault_model(surface_code_circuit(7, p)).p
        r = pr / (1 - pr)
        P = np.zeros(len(pr) + 1); P[0] = 1.0
        for i, x in enumerate(pr):
            P[1:i + 2] = P[1:i + 2] * (1 - x) + P[:i + 1] * x
            P[0] *= 1 - x
        E = np.zeros(4); E[0] = 1
        for x in r:
            E[1:] = E[1:] + x * E[:-1]
        f2g = sum(r[a] * r[b] for a, b in gnn_pairs) / E[2]
        f2m = sum(r[a] * r[b] for a, b in st["exact12"][ps_]["mwpm_w2_fail_sets"]) / E[2]
        f3lb = float(np.sum(r[trip[:, 0]] * r[trip[:, 1]] * r[trip[:, 2]]) / E[3]) if orig else 0.0
        bg, bm = np.full(NB, P[2] * f2g), np.full(NB, P[2] * f2m)
        pg, pm = P[2] * f2g, P[2] * f2m
        for w, a in sorted(st["strata"].items(), key=lambda x: int(x[0])):
            w = int(w); b = a[ps_]; n = a["n"]
            pj = np.array([b["both"], b["gnn_only"], b["mwpm_only"]]) / b["sw"]
            pj = np.append(pj, max(0.0, 1 - pj.sum()))
            rng = np.random.default_rng([3, w])          # same random numbers for every p
            dr = rng.multinomial(n, pj, size=NB) / n
            fg = dr[:, 0] + dr[:, 1]
            fgp = b["GNN"] / b["sw"]
            if w == 3:
                fg, fgp = np.maximum(fg, f3lb), max(fgp, f3lb)
            bg += P[w] * fg; bm += P[w] * (dr[:, 0] + dr[:, 2])
            pg += P[w] * fgp; pm += P[w] * b["MWPM"] / b["sw"]
        point[p], boot[p] = pg / pm, bg / bm
    pl = sorted(point)
    x = np.log(pl)

    def cross(R):
        y = np.log(R)
        for i in range(len(x) - 1):
            if (y[i] > 0) != (y[i + 1] > 0):
                return float(np.exp(x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1])))
        return None

    pc = cross(np.array([point[p] for p in pl]))
    cs = [cross(np.array([boot[p][k] for p in pl])) for k in range(NB)]
    ok = np.array([c for c in cs if c is not None])
    res = {"ratios": {f"{p:g}": float(point[p]) for p in pl},
           "ratio_ci": {f"{p:g}": [float(np.percentile(boot[p], 2.5)), float(np.percentile(boot[p], 97.5))] for p in pl},
           "crossover_point": pc, "draws": NB, "draws_with_crossing": int(len(ok)),
           "crossover_ci": [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))] if len(ok) > 40 else None,
           "draws_gnn_better_everywhere": int(sum(c is None and boot[pl[0]][k] < 1 for k, c in enumerate(cs))),
           "draws_gnn_worse_everywhere": int(sum(c is None and boot[pl[0]][k] >= 1 for k, c in enumerate(cs))),
           "note": "samples are shared across p (common random numbers in the bootstrap)"}
    allout[fn] = res
    print(fn, json.dumps(res), flush=True)
json.dump(allout, open(outp, "w"), indent=1)
