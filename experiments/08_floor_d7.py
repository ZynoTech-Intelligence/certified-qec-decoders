"""(a) Error-floor term from the certified failing pairs; (b) LER of guarded vs plain vs MWPM.

(a) Exact contribution of the known failing weight-2 fault sets to the LER at noise p:
    P_floor(p) ~= sum over failing pairs {i,j} of p_i(p) p_j(p)  (leading order).
    Compare with MWPM's sampled LER, which scales like p^3 at d=5.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.certify import certify  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard import build_table, guarded  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

d = 7
dev = "cuda" if torch.cuda.is_available() else "cpu"
dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
fm0 = fault_model(surface_code_circuit(d, 0.004))
# all failing pairs (re-run certify keeping every example)
Ht, Lt = fm0.H.T.astype(np.uint8), fm0.L.T.astype(np.uint8)
pairs = np.array(list(combinations(range(fm0.num_faults), 2)))
bad = []
for i in range(0, len(pairs), 50_000):
    idx = pairs[i:i + 50_000]
    s = np.bitwise_xor.reduce(Ht[idx], 1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[idx], 1).astype(bool)
    bad.append(idx[np.any(dec.decode_numpy(s) != y, 1)])
bad = np.concatenate(bad)
print(f"failing pairs: {len(bad)}")
table = build_table(fm0, 2)  # pairs only (t=3 table infeasible)
gdec = guarded(table, dec.decode_numpy)
rows = []
for p in [0.001, 0.002, 0.003]:
    fm = fault_model(surface_code_circuit(d, p))
    floor = float(np.sum(fm.p[bad[:, 0]] * fm.p[bad[:, 1]]))
    c = surface_code_circuit(d, p)
    shots = 1_000_000 if p >= 0.002 else 2_000_000
    det, obs = c.compile_detector_sampler(seed=11).sample(shots, separate_observables=True)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    mw = float(np.mean(np.any(m.decode_batch(det).astype(bool) != obs, 1)))
    gn = float(np.mean(np.any(dec.decode_numpy(det) != obs, 1)))
    gg = float(np.mean(np.any(gdec(det) != obs, 1)))
    rows.append(dict(p=p, floor_from_pairs=floor, mwpm=mw, gnn=gn, guarded=gg, shots=shots))
    print(rows[-1], flush=True)
json.dump(dict(pairs=bad.tolist(), rows=rows), open(ROOT / "results/floor_lange_d7.json", "w"), indent=1)
