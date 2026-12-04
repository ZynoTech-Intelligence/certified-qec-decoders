"""A table-free guard triggered by matching (reviewer Q1), certified exactly.

Uniform matcher U: PyMatching graph of Stim's DEM with hyperedges decomposed (decompose_errors=True),
every edge given weight 1, so U returns a correction C (a set of graph edges) of minimum size.
We checked that every graph edge has the detectors and observable of at least one real (graphlike)
fault mechanism, so C is itself a fault set with |C| faults, the same syndrome and logical L(C).

Two triggers (both answer with U's logical when they fire, else ask the network):
  * A ("edge count"):  fire iff |C| <= t.
  * C ("fault count"): fire iff C can be rewritten as at most t fault mechanisms: any subset of edges of C
    whose detectors (XOR) and observable (XOR) equal those of one fault mechanism of the DEM can be
    replaced by that one fault (exact maximum packing of disjoint such subsets, brute force; C has at
    most 2t edges when this is tried).
When a trigger fires, C (or its grouping) is a fault set of size <= t with syndrome s, so by Lemma 1
its logical equals that of every other fault set of size <= t with syndrome s: the answer is right
for every |e| <= t. The guarantee therefore fails exactly on fault sets of size <= t where the
trigger does NOT fire (then the network answers). We count those sets exhaustively:
  Lange d=5: all singles and pairs; Lange d=7: all singles and pairs, the 594 known failing triples
  and 2,000,000 random triples; NVIDIA d=5 (their circuit, p=3e-3): all singles and pairs.
and count the guarded decoder's failures (the network is asked only on the sets where no trigger fires).
Checkpoint per stage/chunk: results/mwpm_guard_ckpt.json (atomic). Final: results/mwpm_guard.json.
"""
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

CKPT = ROOT / "results/mwpm_guard_ckpt.json"
OUT = ROOT / "results/mwpm_guard.json"
CH = 400_000


def save(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def ekey(u, v):
    return (int(u),) if v is None or v < 0 else tuple(sorted((int(u), int(v))))


class MatchGuard:
    def __init__(self, dem_dec, n_det, t, fm=None):
        self.t = t
        # every fault mechanism of the full DEM as (detector set, observable bit)
        self.faultsig = set()
        for j in range(fm.num_faults):
            self.faultsig.add((frozenset(np.flatnonzero(fm.H[:, j]).tolist()), bool(fm.L[0, j])))
        m = pymatching.Matching.from_detector_error_model(dem_dec)
        self.U = pymatching.Matching()
        bad = 0
        self.edge_obs = {}
        for u, v, a in m.edges():
            self.edge_obs[ekey(u, v)] = len(a["fault_ids"]) % 2 == 1
            if v is None:
                self.U.add_boundary_edge(u, fault_ids=a["fault_ids"], weight=1.0, merge_strategy="replace")
            else:
                self.U.add_edge(u, v, fault_ids=a["fault_ids"], weight=1.0, merge_strategy="replace")
        # NVIDIA's circuit has trailing detectors that no fault flips (checked: all-zero rows of H);
        # U only knows detectors that touch an edge, so syndromes are cut to U's size in run().
        self.nU = self.U.num_detectors
        assert self.nU <= n_det
        # hyperedge decompositions: groups of >= 2 edge keys that come from one fault mechanism
        groups = set()
        for inst in dem_dec.flattened():
            if inst.type != "error":
                continue
            comps, cur = [], []
            for tg in inst.targets_copy():
                if tg.is_separator():
                    comps.append(cur); cur = []
                elif tg.is_relative_detector_id():
                    cur.append(tg.val)
            comps.append(cur)
            comps = [c for c in comps if c]
            if len(comps) >= 2:
                if any(len(c) > 2 for c in comps):
                    bad += 1
                    continue
                groups.add(frozenset(ekey(c[0], c[1] if len(c) == 2 else None) for c in comps))
        self.groups = groups
        self.bad_decomp = bad
        self.by_edge = {}
        for g in groups:
            for e in g:
                self.by_edge.setdefault(e, []).append(g)

    def fault_count(self, edges):
        C = sorted({ekey(u, v) for u, v in edges})
        from itertools import combinations as comb
        cand = []
        for r in range(2, len(C) + 1):
            for sub in comb(range(len(C)), r):
                det, ob = set(), False
                for k in sub:
                    det ^= set(C[k]); ob ^= self.edge_obs[C[k]]
                if (frozenset(det), ob) in self.faultsig:
                    cand.append(frozenset(sub))
        best = 0

        def rec(i, used, saved):
            nonlocal best
            best = max(best, saved)
            for k in range(i, len(cand)):
                g = cand[k]
                if not (g & used):
                    rec(k + 1, used | g, saved + len(g) - 1)
        rec(0, frozenset(), 0)
        return len(C) - best

    def run(self, s):
        """s: (B, n_det) bool. Returns (U's logical (B,), fireA (B,), fireC (B,))."""
        assert not s[:, self.nU:].any()
        s = s[:, :self.nU]
        obs, w = self.U.decode_batch(s, return_weights=True)
        obs = obs[:, 0].astype(bool)
        nedge = np.rint(w).astype(int)
        fireA = nedge <= self.t
        fireC = fireA.copy()
        for i in np.flatnonzero((~fireA) & (nedge <= 2 * self.t)):
            fireC[i] = self.fault_count(self.U.decode_to_edges_array(s[i])) <= self.t
        return obs, fireA, fireC


def sets_iter(N, w, chunk):
    buf = []
    for c in combinations(range(N), w):
        buf.append(c)
        if len(buf) == chunk:
            yield np.array(buf); buf = []
    if buf:
        yield np.array(buf)


def main():
    st = json.load(open(CKPT)) if CKPT.exists() else {}
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 2**30 > 1.0 else "cpu"
    print("device", dev, flush=True)
    configs = []
    for d in (5, 7):
        c = surface_code_circuit(d, 1e-3)
        configs.append((f"lange_d{d}", d, fault_model(c), c.detector_error_model(decompose_errors=True)))
    from qecrobust.nvidia import nvidia_circuit, nvidia_fault_model
    cn = nvidia_circuit(5, 3e-3)
    configs.append(("nvidia_d5", 5, nvidia_fault_model(cn),
                    cn.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)))
    for name, d, fm, dem in configs:
        t = (d - 1) // 2
        G = MatchGuard(dem, fm.H.shape[0], t, fm)
        R = st.setdefault(name, {"bad_decomp": G.bad_decomp, "n_groups": len(G.groups)})
        Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
        if name.startswith("lange"):
            from qecrobust.lange import FastLangeDecoder
            net = FastLangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
            nets = {"GNN": lambda s: net.logits_numpy(s, batch=1024)[:, 0] > 0}
        else:
            from qecrobust.nvidia import NvidiaDecoder
            nv = {m: NvidiaDecoder(5, 3e-3, model=m, device=dev) for m in ("fast", "accurate")}
            nets = {"PyMatching": lambda s: nv["fast"].matcher.decode_batch(s)[:, 0].astype(bool),
                    "Fast": lambda s: nv["fast"].decode_numpy(s)[:, 0],
                    "Accurate": lambda s: nv["accurate"].decode_numpy(s)[:, 0]}
        stages = [("w1", 1, None), ("w2", 2, None)]
        if d == 7:
            stages += [("w3_known", 3, np.array(json.load(open(ROOT / "results/triples_lange_d7.json")))),
                       ("w3_random", 3, "random")]
        for sname, w, src in stages:
            S = R.setdefault(sname, {"chunks_done": 0, "n": 0, "fireA": 0, "fireC": 0, "wrong_when_fired": 0,
                                     "examples_unfiredC": [], "unfired_by_type": {},
                                     **{f"fail_{k}": {"guardA": 0, "guardC": 0} for k in nets}})
            if S.get("done"):
                continue
            if isinstance(src, np.ndarray):
                gen = iter([src])
            elif src == "random":
                rng = np.random.default_rng(32)
                def rgen():
                    for _ in range(5):
                        a = rng.integers(0, fm.num_faults, (CH, 3))
                        a = a[(a[:, 0] != a[:, 1]) & (a[:, 0] != a[:, 2]) & (a[:, 1] != a[:, 2])]
                        yield a
                gen = rgen()
            else:
                gen = sets_iter(fm.num_faults, w, CH)
            last = time.time()
            for ci, idx in enumerate(gen):
                if ci < S["chunks_done"]:
                    continue
                s = np.bitwise_xor.reduce(Ht[idx], 1).astype(bool)
                y = np.bitwise_xor.reduce(Lt[idx], 1)[:, 0].astype(bool)
                obs, fA, fC = G.run(s)
                S["n"] += len(idx); S["fireA"] += int(fA.sum()); S["fireC"] += int(fC.sum())
                S["wrong_when_fired"] += int((fC & (obs != y)).sum())
                deg = fm.H.sum(0)
                for r in idx[~fC]:
                    key = "".join(sorted("h" if deg[j] > 2 else "g" for j in r))
                    S["unfired_by_type"][key] = S["unfired_by_type"].get(key, 0) + 1
                if len(S["examples_unfiredC"]) < 20:
                    S["examples_unfiredC"] += idx[~fC][: 20 - len(S["examples_unfiredC"])].tolist()
                for k, f in nets.items():
                    # plain network only where needed: on all sets for w<=2 at d=5 / known triples,
                    # otherwise only on the unfired sets (guard outcome is all we need there)
                    need = ~fA
                    pred = np.zeros(len(idx), bool)
                    if need.any():
                        pred[need] = f(s[need])
                    gA = np.where(fA, obs, pred)
                    gC = np.where(fC, obs, pred)
                    S[f"fail_{k}"]["guardA"] += int((gA != y).sum())
                    S[f"fail_{k}"]["guardC"] += int((gC != y).sum())
                    S[f"fail_{k}"]["plain_on_unfiredA"] = S[f"fail_{k}"].get("plain_on_unfiredA", 0) + int(
                        (pred[need] != y[need]).sum())
                S["chunks_done"] = ci + 1
                if time.time() - last > 180:
                    save(st, CKPT); last = time.time()
                    print(f"[{time.strftime('%H:%M:%S')}] {name} {sname} chunk {ci+1}: n={S['n']:,} "
                          f"fireA {S['fireA']/S['n']:.4f} fireC {S['fireC']/S['n']:.4f} wrong {S['wrong_when_fired']}",
                          flush=True)
            S["done"] = True
            save(st, CKPT)
            print(f"{name} {sname}: n={S['n']:,} unfired(A)={S['n']-S['fireA']:,} unfired(C)={S['n']-S['fireC']:,} "
                  f"wrong_when_fired={S['wrong_when_fired']} "
                  + " ".join(f"{k}:{v}" for k, v in S.items() if k.startswith("fail_")), flush=True)
    save(st, OUT)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
