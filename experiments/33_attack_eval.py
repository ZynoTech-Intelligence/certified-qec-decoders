"""Stronger attack evaluation (reviewer W6).

Part A, recall against complete failure lists (fault pairs, w=2):
  * Lange d=5 GNN (27 failing pairs; recomputed here by full enumeration with the batched port),
  * NVIDIA d=5 Fast (450) and Accurate (281) pipelines (results/nvidia_d5_pairs.json, their circuit, p=3e-3).
  Methods, 10 seeds each, budgets 2e4, 1e5, 4e5 decoder calls (independent runs per budget):
  * random   : uniform random pairs;
  * anneal   : simulated annealing on the logit margin (Lange only: the NVIDIA pipelines end in PyMatching
               and expose no margin);
  * greedy   : greedy local search on the margin (annealing at temperature 0, restart a chain after 20
               steps without improvement; Lange only);
  * expand   : black-box "cluster expansion" (needs only right/wrong): half of each batch is uniform random
               pairs, half are pairs that contain a fault seen in an already found failure (failures share
               faults, App. anatomy). Applies to every decoder.
Part B, capture-recapture at d=7 (failing triples of Lange's GNN): 10 independent annealing runs of 4e5
  calls (seeds 100-104 as in 15_collect_triples_d7.py, plus 105-109), with the authors' graph construction
  (LangeDecoder). Per-run sets are stored; estimates (Lincoln-Petersen, Chapman, Chao2) in 33b.
Checkpoint after every run: results/attack_eval_ckpt.json (atomic). Final results/attack_eval.json.
"""
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import _fails, _margin, annealing_attack, random_attack  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

CKPT = ROOT / "results/attack_eval_ckpt.json"
OUT = ROOT / "results/attack_eval.json"
SEEDS = range(10)
BUDGETS = [20_000, 100_000, 400_000]


def save(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def greedy_attack(fm, decode_logits, w, budget, rng, chains=512, patience=20):
    N = fm.num_faults
    cur = np.sort(np.stack([rng.choice(N, w, replace=False) for _ in range(chains)]), 1)
    e = _margin(fm, decode_logits, cur)
    stall = np.zeros(chains, int)
    found, calls = set(), chains
    while calls + chains <= budget:
        prop = cur.copy()
        pos = rng.integers(0, w, chains)
        prop[np.arange(chains), pos] = rng.integers(0, N, chains)
        ok = np.array([len(set(r)) == w for r in prop])
        prop[~ok] = cur[~ok]
        prop.sort(1)
        e2 = _margin(fm, decode_logits, prop)
        calls += chains
        found |= {tuple(r) for r in prop[e2 < 0]}
        acc = e2 < e
        cur[acc], e[acc] = prop[acc], e2[acc]
        stall = np.where(acc, 0, stall + 1)
        rs = stall >= patience
        if rs.any():
            cur[rs] = np.sort(np.stack([rng.choice(N, w, replace=False) for _ in range(rs.sum())]), 1)
            e[rs] = _margin(fm, decode_logits, cur[rs])
            calls += int(rs.sum())
            stall[rs] = 0
    return found, calls


def expand_attack(fm, decode, w, budget, rng, batch=4096):
    N = fm.num_faults
    found, hot, calls = set(), [], 0
    while calls < budget:
        n = min(batch, budget - calls)
        sets = np.stack([rng.choice(N, w, replace=False) for _ in range(n)])
        if hot:
            h = n // 2
            sets[:h, 0] = np.array(hot)[rng.integers(0, len(hot), h)]
            sets = sets[np.array([len(set(r)) == w for r in sets])]
        sets = np.sort(sets, 1)
        bad = _fails(fm, decode, sets)
        new = {tuple(r) for r in sets[bad]} - found
        found |= new
        for r in new:
            for a in r:
                if a not in hot:
                    hot.append(int(a))
        calls += n
    return found, calls


def main():
    st = json.load(open(CKPT)) if CKPT.exists() else {}
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 2**30 > 1.0 else "cpu"
    print("device", dev, flush=True)
    # ---------------- Part A: Lange d=5 ----------------
    from qecrobust.lange import FastLangeDecoder, LangeDecoder
    fm5 = fault_model(surface_code_circuit(5, 1e-3))
    net5 = FastLangeDecoder(ROOT / "external/lange_models/d5_d_t_5.pt", 5, 5, dev)
    logit5 = lambda s: net5.logits_numpy(s, batch=4096)  # noqa: E731
    dec5 = lambda s: logit5(s) > 0  # noqa: E731
    if "lange_d5_targets" not in st:
        Ht, Lt = fm5.H.T.astype(np.uint8), fm5.L.T.astype(np.uint8)
        P = np.array(list(combinations(range(fm5.num_faults), 2)))
        bad = []
        for i in range(0, len(P), 200_000):
            idx = P[i:i + 200_000]
            bad += [tuple(map(int, r)) for r in idx[_fails(fm5, dec5, idx)]]
        st["lange_d5_targets"] = bad
        save(st, CKPT)
        print("Lange d=5 failing pairs (batched port):", len(bad), flush=True)
    targets = {"lange_d5": {tuple(x) for x in st["lange_d5_targets"]}}
    nv = json.load(open(ROOT / "results/nvidia_d5_pairs.json"))
    targets["nvidia_fast"] = {tuple(x) for x in nv["Fast"]}
    targets["nvidia_accurate"] = {tuple(x) for x in nv["Accurate"]}
    runs = st.setdefault("runs", {})
    plan = [("lange_d5", m) for m in ("random", "anneal", "greedy", "expand")]
    plan += [(k, m) for k in ("nvidia_fast", "nvidia_accurate") for m in ("random", "expand")]
    nvdec = {}
    for model, meth in plan:
        for B in BUDGETS:
            for seed in SEEDS:
                key = f"{model}|{meth}|{B}|{seed}"
                if key in runs:
                    continue
                rng = np.random.default_rng([33, seed, B])
                t0 = time.time()
                if model == "lange_d5":
                    fm, dec, lg = fm5, dec5, logit5
                else:
                    from qecrobust.nvidia import NvidiaDecoder, nvidia_fault_model
                    m = model.split("_")[1]
                    if m not in nvdec:
                        nvdec[m] = NvidiaDecoder(5, 3e-3, model=m, device=dev)
                    fm = nvidia_fault_model(nvdec[m].circuit)
                    dec = nvdec[m].decode_numpy
                if meth == "random":
                    f, c = random_attack(fm, dec, 2, B, rng)
                elif meth == "anneal":
                    f, c = annealing_attack(fm, lg, 2, B, rng)
                elif meth == "greedy":
                    f, c = greedy_attack(fm, lg, 2, B, rng)
                else:
                    f, c = expand_attack(fm, dec, 2, B, rng)
                T = targets[model]
                f = {tuple(map(int, x)) for x in f}
                runs[key] = {"found": len(f), "hit": len(f & T), "targets": len(T), "calls": int(c),
                             "extra_not_in_list": len(f - T), "hits": sorted(f & T), "sec": time.time() - t0}
                save(st, CKPT)
                print(f"[{time.strftime('%H:%M:%S')}] {key}: recall {len(f & T)}/{len(T)} calls {c}", flush=True)
    # ---------------- Part B: d=7 triples, per-run sets ----------------
    trip = st.setdefault("triples_d7", {})
    fm7 = None
    for seed in range(100, 110):
        if str(seed) in trip:
            continue
        if fm7 is None:
            fm7 = fault_model(surface_code_circuit(7, 0.001))
            net7 = LangeDecoder(ROOT / "external/lange_models/d7_d_t_7.pt", 7, 7, dev)
        t0 = time.time()
        f, c = annealing_attack(fm7, net7.logits_numpy, 3, 400_000, np.random.default_rng(seed))
        T = np.array(sorted(f)) if f else np.zeros((0, 3), int)
        if len(T):
            s = np.bitwise_xor.reduce(fm7.H.T.astype(np.uint8)[T], 1).astype(bool)
            y = np.bitwise_xor.reduce(fm7.L.T.astype(np.uint8)[T], 1).astype(bool)
            T = T[np.any(net7.decode_numpy(s) != y, 1)]
        trip[str(seed)] = T.tolist()
        save(st, CKPT)
        print(f"[{time.strftime('%H:%M:%S')}] triples seed {seed}: {len(T)} verified, {time.time()-t0:.0f}s", flush=True)
    save(st, OUT)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
