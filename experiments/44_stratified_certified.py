"""Stratified direct simulation (same design, seeds and fault sets as 31_stratified_d7.py) for a fine-tuned
d=7 Lange GNN, e.g. a certified-trained model from 40_certified_train.py (phase 3).
Differences to 31: the GNN weights come from --model; the guard is not run; the exact MWPM w<=2 stage is
copied from results/stratified_d7.json (same DEM, same p). Because the sampler seeds are those of 31, every
sampled fault set is identical to the one the original GNN and MWPM saw (paired comparison).
Usage: 44_stratified_certified.py --model results/certtrain/d7_certified_s0/model_final.pt --tag s0
Output: results/stratified_d7_cert_<tag>.json (checkpoint _ckpt.json, resumable).

Original docstring of 31:
Direct simulation of the d=7 decoders near the crossover by stratified sampling over the fault count W.

LER(p) = sum_w P(W=w; p) f_w(p),  f_w(p) = Pr(decoder fails | W = w; p).

  * P(W=w; p): exact Poisson-binomial over all N fault mechanisms of Stim's DEM at p.
  * w = 1, 2: exact enumeration (all 6,023 singles and all 18,135,253 pairs). GNN failures at w <= 2 are
    the certified list (0 singles, 8 pairs); MWPM is enumerated here at every p; the guarded decoder
    is exact at w <= 3 by Theorem 1 (its answers come from the table).
  * w = 3..W_S: fault sets drawn EXACTLY from the conditional law Pr(e | W = w; p) prod_{j in e} r_j with
    r_j = p_j/(1-p_j) (conditional Bernoulli sampling, sequential inverse-CDF on elementary symmetric
    polynomials). Samples are drawn at p0 = 2e-4; for other p every sample gets the exact importance weight
    prod_j r_j(p)/r_j(p0) * e_w(r(p0))/e_w(r(p)) (the prior shape changes by < 5e-5 between 1.5e-4 and
    3e-4, so all weights are 1 within 1e-3). Each sampled fault set is turned into its syndrome and
    true logical flip, and every decoder is run on it: this is a direct simulation of circuit-level shots
    with exactly w faults, independent of the earlier spectrum fit (12/14/28).
  * w > W_S: not sampled; its mass P(W > W_S) is added to the upper band end as certain failure.
Decoders: Lange GNN (published d=7 weights; batched k-NN port, checked to give the same predictions),
Guard3 + GNN, PyMatching built from the DEM at each p.
Checkpoint: results/stratified_d7_ckpt.json (atomic), resumable; final results/stratified_d7.json.
"""
import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402
from qecrobust.lange import FastLangeDecoder  # noqa: E402

D = 7
P0 = 2e-4
P_LIST = [1.5e-4, 2e-4, 3e-4]
TARGET = {3: 30_000_000, 4: 30_000_000, 5: 8_000_000, 6: 3_000_000, 7: 1_000_000, 8: 400_000,
          9: 200_000, 10: 200_000}
CHUNK = 200_000
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
ARGS = ap.parse_args()
CKPT = ROOT / f"results/stratified_d7_cert_{ARGS.tag}_ckpt.json"
OUT = ROOT / f"results/stratified_d7_cert_{ARGS.tag}.json"
DECS = ("GNN", "GNN+guard", "MWPM")


def save(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def esp_suffix(r, K):
    """E[k, j] = e_k(r_j, ..., r_{N-1}), k = 0..K, j = 0..N."""
    N = len(r)
    E = np.zeros((K + 1, N + 1))
    E[0] = 1.0
    for j in range(N - 1, -1, -1):
        E[1:, j] = E[1:, j + 1] + r[j] * E[:-1, j + 1]
    return E


def sample_cond(E, w, B, rng):
    """Exact draws of w-subsets with Pr ~ prod r_j (first included index via inverse CDF on E[k])."""
    N = E.shape[1] - 1
    out = np.empty((B, w), np.int64)
    s = np.zeros(B, np.int64)
    negE = [-E[k] for k in range(w + 1)]
    for step in range(w):
        k = w - step
        u = 1.0 - rng.random(B)                      # in (0, 1]
        v = (1.0 - u) * E[k][s]                      # in [0, E_k(s))
        j = np.searchsorted(negE[k], -v, side="left") - 1   # largest j with E_k(j) > v
        j = np.clip(j, s, N - k)
        out[:, step] = j
        s = j + 1
    return out


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    free = torch.cuda.mem_get_info()[0] / 2**30 if dev == "cuda" else 0
    if dev == "cuda" and free < 1.2:
        dev = "cpu"
    print("device", dev, flush=True)
    fms = {p: fault_model(surface_code_circuit(D, p)) for p in P_LIST}
    fm = fms[P0]
    N = fm.num_faults
    for p in P_LIST:
        assert np.array_equal(fms[p].H, fm.H) and np.array_equal(fms[p].L, fm.L)
    r = {p: fms[p].p / (1 - fms[p].p) for p in P_LIST}
    K = max(TARGET)
    E0 = esp_suffix(r[P0], K)
    ew = {p: esp_suffix(r[p], K)[:, 0] for p in P_LIST}
    logrho = {p: np.log(r[p] / r[P0]) for p in P_LIST}
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    net = FastLangeDecoder(ROOT / f"external/lange_models/d{D}_d_t_{D}.pt", D, D, dev)
    net.model.load_state_dict(torch.load(ROOT / ARGS.model, map_location=dev))
    net.model.eval()
    mw = {p: pymatching.Matching.from_detector_error_model(
        surface_code_circuit(D, p).detector_error_model(decompose_errors=True)) for p in P_LIST}

    def gnn(s):
        with torch.no_grad():
            return net.logits_numpy(s, batch=1024)[:, 0] > 0

    st = json.load(open(CKPT)) if CKPT.exists() else {}
    # ---------- stage 0: sanity check of the batched port on all known failing sets ----------
    if "sanity" not in st:
        pairs = [[38, 839], [39, 839], [92, 1530], [897, 1038], [2728, 5508], [3469, 4354], [3469, 4570],
                 [3470, 3664]]
        trip = json.load(open(ROOT / "results/triples_lange_d7.json"))
        sanity = {}
        for name, sets in (("pairs", pairs), ("triples", trip)):
            a = np.array(sets)
            s = np.bitwise_xor.reduce(Ht[a], 1).astype(bool)
            y = np.bitwise_xor.reduce(Lt[a], 1)[:, 0].astype(bool)
            sanity[name] = {"n": len(a), "fast_port_fails": int((gnn(s) != y).sum())}
        st["sanity"] = sanity
        print("sanity", sanity, flush=True)
        save(st, CKPT)
    # ---------- stage 1: exact w = 1, 2 for MWPM at every p ----------
    if "exact12" not in st:
        st["exact12"] = json.load(open(ROOT / "results/stratified_d7.json"))["exact12"]
        save(st, CKPT)
    if "exact12" not in st:
        ex = {}
        for p in P_LIST:
            s1 = fm.H.T.astype(bool)
            f1 = int((mw[p].decode_batch(s1)[:, 0].astype(bool) != Lt[:, 0].astype(bool)).sum())
            bad2 = []
            for i in range(N - 1):
                S = (Ht[i] ^ Ht[i + 1:]).astype(bool)
                Y = (Lt[i, 0] ^ Lt[i + 1:, 0]).astype(bool)
                bad = np.flatnonzero(mw[p].decode_batch(S)[:, 0].astype(bool) != Y)
                bad2 += [[i, i + 1 + int(b)] for b in bad]
            ex[str(p)] = {"mwpm_w1_fail": f1, "mwpm_w2_fail_sets": bad2}
            print(f"p={p:g}: MWPM fails {f1}/{N} singles, {len(bad2)} of {N*(N-1)//2} pairs", flush=True)
        st["exact12"] = ex
        save(st, CKPT)
    # ---------- stage 2: sampled strata ----------
    g3 = None  # guard not run here
    acc = st.setdefault("strata", {})
    chunks = []
    npass = max(t // CHUNK for t in TARGET.values())
    for k in range(npass):
        for w, tgt in TARGET.items():
            if k < max(1, tgt // CHUNK):
                chunks.append((w, k))
    last = time.time()
    t_start = time.time()
    for ci, (w, k) in enumerate(chunks):
        a = acc.setdefault(str(w), {"done": [], "n": 0, "found_gnn": [], "found_mwpm": [], "found_guard": [],
                                    **{str(p): {"sw": 0.0, "sw2": 0.0, **{x: 0.0 for x in DECS},
                                                "both": 0.0, "gnn_only": 0.0, "mwpm_only": 0.0,
                                                "guard_changed": 0.0, "n_fail": {x: 0 for x in DECS}}
                                       for p in P_LIST}})
        if k in a["done"]:
            continue
        rng = np.random.default_rng([31, w, k])
        sets = sample_cond(E0, w, CHUNK, rng)
        s = np.bitwise_xor.reduce(Ht[sets], 1).astype(bool)
        y = np.bitwise_xor.reduce(Lt[sets], 1)[:, 0].astype(bool)
        fg = gnn(s) != y
        pred = fg ^ y
        gpred = pred.copy()  # guard not run: GNN+guard columns are just the GNN here
        fgd = gpred != y
        for p in P_LIST:
            lw = logrho[p][sets].sum(1) + np.log(ew[P0][w]) - np.log(ew[p][w])
            wt = np.exp(lw)
            fm_ = mw[p].decode_batch(s)[:, 0].astype(bool) != y
            b = a[str(p)]
            b["sw"] += float(wt.sum()); b["sw2"] += float((wt ** 2).sum())
            b["GNN"] += float(wt[fg].sum()); b["GNN+guard"] += float(wt[fgd].sum()); b["MWPM"] += float(wt[fm_].sum())
            b["both"] += float(wt[fg & fm_].sum()); b["gnn_only"] += float(wt[fg & ~fm_].sum())
            b["mwpm_only"] += float(wt[~fg & fm_].sum()); b["guard_changed"] += float(wt[gpred != pred].sum())
            for x, f in (("GNN", fg), ("GNN+guard", fgd), ("MWPM", fm_)):
                b["n_fail"][x] += int(f.sum())
            if p == P0 and w <= 4:
                if w == 3:
                    a["found_gnn"] += sets[fg].tolist()
                    a["found_mwpm"] += sets[fm_].tolist()
                a["found_guard"] += sets[fgd].tolist()
        a["n"] += CHUNK
        a["done"].append(k)
        if time.time() - last > 180 or ci == len(chunks) - 1:
            save(st, CKPT)
            last = time.time()
            tot = sum(v["n"] for v in acc.values())
            print(f"[{time.strftime('%H:%M:%S')}] chunk {ci+1}/{len(chunks)} w={w}: total sampled {tot:,} "
                  f"({(time.time()-t_start)/60:.1f} min this run); "
                  + " ".join(f"w{ww}:{v['n']//1000}k G{v[str(P0)]['n_fail']['GNN']}/M{v[str(P0)]['n_fail']['MWPM']}"
                             for ww, v in sorted(acc.items(), key=lambda x: int(x[0]))), flush=True)
    save(st, CKPT)
    st['note'] = "The guard is NOT run in this script: the 'GNN+guard' columns, 'found_guard' and 'guard_changed' are the plain GNN (guard_changed is always 0). Guard3 results for these networks come from 49_strat_flags.py and 53_phase4_stats.py."
    save(st, OUT)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
