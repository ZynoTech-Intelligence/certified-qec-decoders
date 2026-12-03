"""Exact check that a circuit has no undetectable logical error of weight <= w_max (w_max <= 6).

Usage: 24_exact_distance.py {uniform,nvidia} d w_max

Method (exact, not a heuristic):
 1. Build T2 = {syndrome of every fault set of size <= 2 -> logical}. While building, any two
    entries with the same syndrome and different logical form a logical error of size <= 4;
    the script records it. If none exists, T2's logical value per syndrome is unique.
 2. Any logical error E (H E = 0, L E = 1) with |E| <= w_max contains a fault e0 with L = 1.
    Start from e0. While the accumulated syndrome s is nonzero, E must contain an unchosen fault
    that flips D = min(s) (the remaining faults of E have syndrome s). Branch over all faults
    that flip D. After K = w_max - 3 forced choices the remainder R has |R| <= 3 and H R = s.
    Either |R| <= 2 (s in T2) or R contains a fault a flipping D(s) with R minus a in T2.
    With step 1 clean, T2 gives the unique logical of R minus a, so the check is exact.
 A hit gives a fault multiset whose symmetric difference is a nonempty logical error of size
 <= w_max. No hit over all branches proves that every logical error has size > w_max.
Checkpoints progress (index of e0) to results/exact_distance_<model>_d<d>.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

model, d, w_max = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
assert 4 <= w_max <= 6
out_path = ROOT / f"results/exact_distance_{model}_d{d}_w{w_max}.json"
if model == "uniform":
    fm = fault_model(surface_code_circuit(d, 1e-3))
else:
    from qecrobust.nvidia import nvidia_circuit, nvidia_fault_model  # noqa: E402
    fm = nvidia_fault_model(nvidia_circuit(d, 3e-3))
H = fm.H.T.astype(bool)                       # (N, n_det)
N, n_det = H.shape
assert fm.L.shape[0] == 1, "single observable assumed"
Lb = fm.L[0].astype(np.int64)
Hp = np.packbits(H.astype(np.uint8), axis=1)
faults_on = [np.flatnonzero(H[:, j]) for j in range(n_det)]
deg = np.array([len(f) for f in faults_on])
print(f"{model} d={d}: N={N}, detectors={n_det}, faults per detector max {deg.max()} mean {deg.mean():.1f}, "
      f"faults with L=1: {int(Lb.sum())}, empty-syndrome faults: {int((~H.any(1)).sum())}", flush=True)

t0 = time.time()
res = {"model": model, "d": d, "w_max": w_max, "N": N, "n_det": n_det}
# step 1: T2 with collision check
zero = bytes(Hp.shape[1])
T = {zero: 0}
small_logical = None
for i in range(N):
    k = Hp[i].tobytes()
    if k in T and T[k] != Lb[i]:
        small_logical = small_logical or [int(i)]
    T.setdefault(k, int(Lb[i]))
for i in range(N - 1):
    S = Hp[i] ^ Hp[i + 1:]
    L = (Lb[i] ^ Lb[i + 1:]).tolist()
    for j, (row, l) in enumerate(zip(S, L)):
        k = row.tobytes()
        v = T.get(k)
        if v is None:
            T[k] = l
        elif v != l and small_logical is None:
            small_logical = [int(i), int(i + 1 + j)]
    if i % 1000 == 0:
        print(f"  T2: {i}/{N} rows, {len(T):,} keys, {time.time()-t0:.0f}s", flush=True)
res["T2_keys"] = len(T)
res["T2_build_s"] = round(time.time() - t0, 1)
res["collision_found_upto4"] = small_logical
print(f"T2 built: {len(T):,} keys in {res['T2_build_s']} s; collision (logical of size <= 4): {small_logical}",
      flush=True)
if small_logical is not None:
    res["result"] = "logical error of size <= 4 exists (T2 collision)"
    json.dump(res, open(out_path, "w"), indent=1)
    sys.exit(0)

K = w_max - 3            # chosen faults (e0 included) before the <= 3 lookup, 1 <= K <= 3
done = json.load(open(out_path)).get("e0_done", 0) if out_path.exists() else 0
hits, nodes, lookups = [], 0, 0
starts = np.flatnonzero(Lb == 1)
last_ck = time.time()


def rem_logicals(s_bytes, s_bool):
    """All logical values of fault sets of size <= 3 with syndrome s (exact given step 1)."""
    global lookups
    vals = set()
    v = T.get(s_bytes)
    lookups += 1
    if v is not None:
        vals.add(v)
    fired = np.flatnonzero(s_bool)
    if len(fired):
        key = np.frombuffer(s_bytes, np.uint8)
        for a in faults_on[fired[0]]:
            v = T.get((key ^ Hp[a]).tobytes())
            lookups += 1
            if v is not None:
                vals.add(v ^ int(Lb[a]))
    return vals


def search(s_bool, lacc, chosen):
    global nodes
    nodes += 1
    if not s_bool.any():
        if lacc == 1:
            hits.append(list(map(int, chosen)))
        return
    if len(chosen) == K:
        if (1 ^ lacc) in rem_logicals(np.packbits(s_bool.astype(np.uint8)).tobytes(), s_bool):
            hits.append(list(map(int, chosen)) + ["<=3 more"])
        return
    D = np.flatnonzero(s_bool)[0]
    for a in faults_on[D]:
        search(s_bool ^ H[a], lacc ^ int(Lb[a]), chosen + [a])


for n, e0 in enumerate(starts):
    if n < done:
        continue
    if True:
        search(H[e0].copy(), 1, [e0])
    if hits:
        break
    if time.time() - last_ck > 180:
        json.dump({**res, "e0_done": n + 1, "nodes": nodes}, open(out_path, "w"), indent=1)
        last_ck = time.time()
        print(f"  search: {n+1}/{len(starts)} starts, {nodes:,} nodes, {lookups:,} lookups, "
              f"{time.time()-t0:.0f}s", flush=True)

res.update({"e0_done": int(len(starts)) if not hits else None, "starts": int(len(starts)),
            "nodes": nodes, "lookups": lookups, "total_s": round(time.time() - t0, 1),
            "hits": hits[:5],
            "result": (f"logical error of size <= {w_max} found" if hits else
                       f"PROVEN: no undetectable logical error of size <= {w_max}")})
print(res["result"], f"({res['total_s']} s, {nodes:,} nodes, {lookups:,} lookups)", flush=True)
json.dump(res, open(out_path, "w"), indent=1)
