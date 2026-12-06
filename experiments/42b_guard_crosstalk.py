"""Guard when the true noise has mechanisms the table does not know (phase 3, noise-mismatch test, part 2).

42_guard_mismatch.py showed that NVIDIA's 25-parameter model and its uniform option have exactly the same
fault mechanisms on the d=5 circuit (same H, L; only the rates differ), and that the t=2 table does not depend
on p, so those mismatches cannot change the guard. Here the TEST noise adds a mechanism class the table was
not built for: once per round (after the first TICK of every 6), two-qubit depolarizing crosstalk DEPOLARIZE2(q) on every horizontally
adjacent pair of data qubits (q = p * XT). The table (t=2) is built from NVIDIA's model WITHOUT crosstalk.
(a) Exact: every single and pair of the test DEM (with crosstalk) is looked up: hits, wrong hits, misses.
(b) Sampled: 500,000 shots of the crosstalk circuit at p = 1e-3 and 3e-3 (seed 22); NVIDIA Fast (matcher
    from the crosstalk-free DEM, as deployed) vs guarded with the crosstalk-free table, and guarded with a
    table built from the true (crosstalk) DEM for reference. Paired counts.
Output: results/guard_crosstalk.json
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import stim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.nvidia import NvidiaDecoder, nvidia_circuit, nvidia_fault_model  # noqa: E402

D, XT, SHOTS = 5, 0.5, 500_000
PAIRS = [(r * D + c, r * D + c + 1) for r in range(D) for c in range(D - 1)]


def with_crosstalk(c, q):
    out = stim.Circuit()
    nt = 0
    for ins in c.flattened():
        out.append(ins)
        if ins.name == "TICK":
            nt += 1
        if ins.name == "TICK" and nt % 6 == 1:
            for par in (0, 1):
                t = [x for (a, b) in PAIRS if (a % D) % 2 == par for x in (a, b)]
                out.append("DEPOLARIZE2", t, q)
    return out


def table(fm):
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    sets = [(i, i) for i in range(fm.num_faults)] + list(combinations(range(fm.num_faults), 2))
    S = np.array(sets)
    one = S[:, 0] == S[:, 1]
    syn = Ht[S[:, 0]] ^ np.where(one[:, None], 0, Ht[S[:, 1]])
    log = Lt[S[:, 0], 0] ^ np.where(one, 0, Lt[S[:, 1], 0])
    tab, conf = {}, 0
    for k in range(len(S)):
        key = np.packbits(syn[k]).tobytes()
        v = tab.get(key)
        if v is None:
            tab[key] = int(log[k])
        elif v != log[k]:
            conf += 1
    return tab, syn, log, conf


out = {"xt_factor": XT, "crosstalk_pairs": len(PAIRS)}
base = nvidia_fault_model(nvidia_circuit(D, 1e-3))
tab0, _, _, c0 = table(base)
xt = nvidia_fault_model(with_crosstalk(nvidia_circuit(D, 1e-3), 1e-3 * XT))
tabx, syn, log, cx = table(xt)
out.update({"N_base": int(base.num_faults), "N_crosstalk": int(xt.num_faults), "conflicts_base": c0,
            "conflicts_crosstalk_table": cx})
print(out, flush=True)
hits = wrong = 0
for k in range(len(syn)):
    v = tab0.get(np.packbits(syn[k]).tobytes())
    if v is not None:
        hits += 1; wrong += int(v != log[k])
out["exact_test_xt_table_base"] = {"sets": int(len(syn)), "hits": hits, "wrong": wrong, "miss": int(len(syn) - hits)}
print(out["exact_test_xt_table_base"], flush=True)
for p in (1e-3, 3e-3):
    dec = NvidiaDecoder(D, p, model="fast", batch=2048)
    smp = with_crosstalk(nvidia_circuit(D, p), p * XT).compile_detector_sampler(seed=22)
    r = {"shots": SHOTS, "net": 0, "guard_base": 0, "guard_true": 0, "hit_base": 0, "fixed": 0, "broken": 0}
    for c in range(0, SHOTS, 100_000):
        det, obs = smp.sample(100_000, separate_observables=True)
        y = obs[:, 0]
        net = dec.decode_numpy(det)[:, 0]
        g0, gt = net.copy(), net.copy()
        for i, row in enumerate(det):
            k = np.packbits(row).tobytes()
            v = tab0.get(k)
            if v is not None:
                g0[i] = bool(v); r["hit_base"] += 1
            v = tabx.get(k)
            if v is not None:
                gt[i] = bool(v)
        r["net"] += int((net != y).sum()); r["guard_base"] += int((g0 != y).sum()); r["guard_true"] += int((gt != y).sum())
        r["fixed"] += int(((net != y) & (g0 == y)).sum()); r["broken"] += int(((net == y) & (g0 != y)).sum())
        print(p, c, r, flush=True)
    out[f"sampled_p{p:g}"] = r
json.dump(out, open(ROOT / "results/guard_crosstalk.json", "w"), indent=1)
print("DONE", flush=True)
