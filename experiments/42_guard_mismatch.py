"""Guard under a mismatched noise model (phase 3, reviewers' "noise-mismatch test").

Circuit: NVIDIA's d=5 memory-Z circuit (their MemoryCircuit, rotation XV, 5 rounds). Two noise models on
the SAME circuit layout:
  * nv : NVIDIA's 25-parameter model, NoiseModel.from_single_p(p)  (what the pre-decoder was trained for)
  * un : NVIDIA's own uniform option (noise_model=None; idle = 1q = 2q = p, SPAM = 2p/3)
Guard tables (t = 2) are built from the DEM of one model and used on shots / fault sets of the other.
(1) p-scaling: the table depends only on which fault mechanisms exist (H, L), not on their rates; we check
    that the tables built at p = 1e-3 and p = 3e-3 are identical, for both models.
(2) Exact: for every single and pair of the TEST model's DEM, look up its syndrome in the BUILD model's table:
    counts of hits, and of hits that give the wrong logical (a wrong guard answer on a <= t fault set).
(3) Sampled: shots of the nv model at p = 1e-3 and 3e-3 (seed 21); decoders: NVIDIA Fast (pre-decoder +
    PyMatching, matcher from the nv DEM at the test p), guarded with the nv table (matched), guarded with
    the un table (mismatched). Paired counts.
Output: results/guard_mismatch.json
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.nvidia import NvidiaDecoder, nvidia_circuit, nvidia_fault_model  # noqa: E402
from qec.surface_code.memory_circuit import MemoryCircuit  # noqa: E402

D, T = 5, 2
SHOTS = 500_000


def uniform_circuit(p):
    mc = MemoryCircuit(distance=D, idle_error=p, sqgate_error=p, tqgate_error=p, spam_error=(2.0 / 3.0) * p,
                       n_rounds=D, basis="Z", code_rotation="XV", noise_model=None, add_boundary_detectors=True)
    mc.set_error_rates()
    return mc.stim_circuit


def table(fm):
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    tab = {}
    sets = [(i,) for i in range(fm.num_faults)] + list(combinations(range(fm.num_faults), 2))
    S = np.array([list(s) + [s[0]] * (2 - len(s)) for s in sets])
    one = np.array([len(s) == 1 for s in sets])
    syn = Ht[S[:, 0]] ^ np.where(one[:, None], 0, Ht[S[:, 1]])
    log = Lt[S[:, 0], 0] ^ np.where(one, 0, Lt[S[:, 1], 0])
    conflicts = 0
    for k in range(len(S)):
        key = np.packbits(syn[k]).tobytes()
        v = tab.get(key)
        if v is None:
            tab[key] = int(log[k])
        elif v != log[k]:
            conflicts += 1
    return tab, syn, log, conflicts


out = {}
fms = {}
for name, mk in (("nv", nvidia_circuit), ("un", uniform_circuit)):
    for p in (1e-3, 3e-3):
        fms[(name, p)] = nvidia_fault_model(mk(D, p) if name == "nv" else mk(p))
for name in ("nv", "un"):
    a, b = fms[(name, 1e-3)], fms[(name, 3e-3)]
    out[f"{name}_N"] = int(a.num_faults)
    same = a.num_faults == b.num_faults and (a.H != b.H).nnz == 0 and (a.L != b.L).nnz == 0 \
        if hasattr(a.H, "nnz") else (a.num_faults == b.num_faults and np.array_equal(a.H, b.H) and np.array_equal(a.L, b.L))
    out[f"{name}_mechanisms_identical_p1e-3_vs_p3e-3"] = bool(same)
    print(name, "N", a.num_faults, "same H,L across p:", same, flush=True)
tabs = {}
for name in ("nv", "un"):
    tab, syn, log, c = table(fms[(name, 1e-3)])
    tabs[name] = (tab, syn, log)
    out[f"{name}_table_entries"] = len(tab)
    out[f"{name}_table_conflicts"] = c
    print(name, "table", len(tab), "conflicts", c, flush=True)
for test, build in (("nv", "un"), ("un", "nv")):
    _, syn, log = tabs[test]
    tab = tabs[build][0]
    hits = wrong = 0
    for k in range(len(syn)):
        v = tab.get(np.packbits(syn[k]).tobytes())
        if v is not None:
            hits += 1
            wrong += int(v != log[k])
    out[f"exact_test_{test}_table_{build}"] = {"sets": int(len(syn)), "hits": hits, "wrong": wrong}
    print("exact test", test, "table", build, hits, wrong, "of", len(syn), flush=True)

tn, tu = tabs["nv"][0], tabs["un"][0]
for p in (1e-3, 3e-3):
    dec = NvidiaDecoder(D, p, model="fast", batch=2048)
    smp = nvidia_circuit(D, p).compile_detector_sampler(seed=21)
    r = {"shots": SHOTS, "net": 0, "guard_nv": 0, "guard_un": 0, "hit_nv": 0, "hit_un": 0,
         "changed_un_vs_nv": 0}
    for c in range(0, SHOTS, 100_000):
        det, obs = smp.sample(100_000, separate_observables=True)
        y = obs[:, 0]
        net = dec.decode_numpy(det)[:, 0]
        keys = [np.packbits(row).tobytes() for row in det]
        g_nv, g_un = net.copy(), net.copy()
        for i, k in enumerate(keys):
            v = tn.get(k)
            if v is not None:
                g_nv[i] = bool(v); r["hit_nv"] += 1
            v = tu.get(k)
            if v is not None:
                g_un[i] = bool(v); r["hit_un"] += 1
        r["net"] += int((net != y).sum()); r["guard_nv"] += int((g_nv != y).sum())
        r["guard_un"] += int((g_un != y).sum()); r["changed_un_vs_nv"] += int((g_nv != g_un).sum())
        print(p, c, r, flush=True)
    out[f"sampled_nv_p{p:g}"] = r
json.dump(out, open(ROOT / "results/guard_mismatch.json", "w"), indent=1)
print(json.dumps(out, indent=1))
