"""Per-set outcome flags for the d=7 stratified simulation (phase 4): Guard3 re-analysis and paired tests.

The stratified runs (31_stratified_d7.py, 44_stratified_certified.py) draw the SAME fault sets for every model
(rng [31, w, k] for chunk k of stratum w). 44 did not run the guard (its "GNN+guard" columns were the plain
GNN). This script regenerates the sets exactly and stores sparse per-set flags so that any two decoders can be
compared on the same sets (paired) and the Guard3 table guard can be added to any trained network.

  --stage common : model-independent, CPU. Per chunk: sum of importance weights per p; Guard3 answer for every
                   set (packed 'answered' bits, and the indices where the guard answer is WRONG, which Theorem 1
                   says cannot happen for w <= 3); MWPM (PyMatching, DEM at each p) failing indices per p; and
                   the per-p weights of every stored index. -> results/strat_flags/common.npz (+ ckpt).
  --stage model --tag T --model M : GNN failing indices per chunk for one network. w = 3, 4 from the failing
                   sets that 44 stored at p0 (found_guard == GNN fails in 44 runs, checked against n_fail);
                   w >= 5 by running the network on the regenerated sets (GPU). -> results/strat_flags/T.npz.
Usage: 49_strat_flags.py --stage common
       49_strat_flags.py --stage model --tag s0 --model results/certtrain/d7_certified_s0/model_final.pt
"""
import argparse
import os
import sys
import time
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

D, P0, P_LIST = 7, 2e-4, [1.5e-4, 2e-4, 3e-4]
TARGET = {3: 30_000_000, 4: 30_000_000, 5: 8_000_000, 6: 3_000_000, 7: 1_000_000, 8: 400_000,
          9: 200_000, 10: 200_000}
CHUNK = 200_000
OUTD = ROOT / "results/strat_flags"
OUTD.mkdir(exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True)
ap.add_argument("--tag", default=None)
ap.add_argument("--model", default=None)
A = ap.parse_args()


def esp_suffix(r, K):
    N = len(r)
    E = np.zeros((K + 1, N + 1)); E[0] = 1.0
    for j in range(N - 1, -1, -1):
        E[1:, j] = E[1:, j + 1] + r[j] * E[:-1, j + 1]
    return E


def sample_cond(E, w, B, rng):  # identical to 31/44
    N = E.shape[1] - 1
    out = np.empty((B, w), np.int64)
    s = np.zeros(B, np.int64)
    negE = [-E[k] for k in range(w + 1)]
    for step in range(w):
        k = w - step
        u = 1.0 - rng.random(B)
        v = (1.0 - u) * E[k][s]
        j = np.searchsorted(negE[k], -v, side="left") - 1
        j = np.clip(j, s, N - k)
        out[:, step] = j
        s = j + 1
    return out


fms = {p: fault_model(surface_code_circuit(D, p)) for p in P_LIST}
fm = fms[P0]
r = {p: fms[p].p / (1 - fms[p].p) for p in P_LIST}
E0 = esp_suffix(r[P0], max(TARGET))
ew = {p: esp_suffix(r[p], max(TARGET))[:, 0] for p in P_LIST}
logrho = {p: np.log(r[p] / r[P0]) for p in P_LIST}
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
chunks = []
for k in range(max(t // CHUNK for t in TARGET.values())):
    for w, tgt in TARGET.items():
        if k < max(1, tgt // CHUNK):
            chunks.append((w, k))


def gen(w, k):
    sets = sample_cond(E0, w, CHUNK, np.random.default_rng([31, w, k]))
    s = np.bitwise_xor.reduce(Ht[sets], 1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[sets], 1)[:, 0].astype(bool)
    return sets, s, y


def weights(sets, w):
    return np.stack([np.exp(logrho[p][sets].sum(1) + np.log(ew[P0][w]) - np.log(ew[p][w])) for p in P_LIST], 1)


def save_npz(path, d):
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, path)


def load_npz(path):
    return dict(np.load(path, allow_pickle=True)) if path.exists() else {}


if A.stage == "common":
    import pymatching
    from qecrobust.guard3 import Guard3
    CK = OUTD / "common.npz"
    st = load_npz(CK)
    mw = {p: pymatching.Matching.from_detector_error_model(
        surface_code_circuit(D, p).detector_error_model(decompose_errors=True)) for p in P_LIST}
    t0 = time.time()
    g3 = Guard3(fm, verbose=False)
    print(f"guard table built {time.time()-t0:.0f}s", flush=True)
    last = time.time()
    for ci, (w, k) in enumerate(chunks):
        key = f"{w}_{k}"
        if f"sw_{key}" in st:
            continue
        sets, s, y = gen(w, k)
        wt = weights(sets, w)
        ans = np.zeros(CHUNK, bool); gp = np.zeros(CHUNK, bool)
        for i in range(CHUNK):
            h = g3.lookup(s[i])
            if h is not None:
                ans[i] = True; gp[i] = bool(h & 1)
        gwrong = np.flatnonzero(ans & (gp != y))
        st[f"sw_{key}"] = wt.sum(0)
        st[f"ans_{key}"] = np.packbits(ans)
        st[f"gwrong_{key}"] = gwrong
        st[f"gwrong_wt_{key}"] = wt[gwrong]
        for pi, p in enumerate(P_LIST):
            fmw = np.flatnonzero(mw[p].decode_batch(s)[:, 0].astype(bool) != y)
            st[f"mwpm{pi}_{key}"] = fmw
            st[f"mwpm{pi}_wt_{key}"] = wt[fmw]
        print(f"[{time.strftime('%H:%M:%S')}] {ci+1}/{len(chunks)} w={w} k={k} answered {ans.sum()} guard_wrong "
              f"{len(gwrong)} mwpm(p0) {len(st[f'mwpm1_{key}'])}", flush=True)
        if time.time() - last > 180 or ci == len(chunks) - 1:
            save_npz(CK, st); last = time.time()
    save_npz(CK, st)
    print("DONE", flush=True)

elif A.stage == "model":
    import torch
    from qecrobust.lange import FastLangeDecoder
    CK = OUTD / f"{A.tag}.npz"
    st = load_npz(CK)
    sj = json.load(open(ROOT / f"results/stratified_d7_cert_{A.tag}.json"))
    found = {}
    # released network (tag "released"): script 31 kept the GNN failing list only for w=3, so w=4 is run on the network.
    NET_W = (4,) if A.tag == "released" else ()
    for w in (3, 4):
        if w in NET_W:
            found[w] = set(); continue
        lst = sj["strata"][str(w)]["found_guard"]
        assert len(lst) == sj["strata"][str(w)][str(P0)]["n_fail"]["GNN"], "found list != GNN fails"
        found[w] = {tuple(x) for x in lst}
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 2**30 > 0.8 else "cpu"
    net = FastLangeDecoder(ROOT / f"external/lange_models/d{D}_d_t_{D}.pt", D, D, dev)
    net.model.load_state_dict(torch.load(ROOT / A.model, map_location=dev))
    net.model.eval()
    last = time.time()
    for ci, (w, k) in enumerate(chunks):
        key = f"{w}_{k}"
        if f"gnn_{key}" in st:
            continue
        sets, s, y = gen(w, k)
        if w <= 4 and w not in NET_W:
            fl = np.array([tuple(x) in found[w] for x in sets.tolist()]) if found[w] else np.zeros(CHUNK, bool)
        else:
            with torch.no_grad():
                fl = (net.logits_numpy(s, batch=1024)[:, 0] > 0) != y
        idx = np.flatnonzero(fl)
        st[f"gnn_{key}"] = idx
        st[f"gnn_wt_{key}"] = weights(sets[idx], w)
        if time.time() - last > 180 or ci == len(chunks) - 1:
            save_npz(CK, st); last = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] {A.tag} {ci+1}/{len(chunks)}", flush=True)
    # consistency with the JSON counts
    for w in TARGET:
        n = sum(len(st[f"gnn_{w}_{k}"]) for (ww, k) in chunks if ww == w)
        assert n == sj["strata"][str(w)][str(P0)]["n_fail"]["GNN"], (w, n)
    st["checked"] = np.array(1)
    save_npz(CK, st)
    print("DONE (GNN fail counts match the 44 JSON in every stratum)", flush=True)
