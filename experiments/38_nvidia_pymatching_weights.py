"""Why does PyMatching fail on 588 pairs on NVIDIA's d=5 model? (review 5 m2, review 4 M6)

Enumerates all 1,422,141 fault pairs of NVIDIA's d=5 circuit (faults from the undecomposed DEM, as in the
certificate) and decodes them with PyMatching built from the decomposed DEM in three ways:
  * weights from the DEM at p=3e-3 (the certificate setting; should reproduce 588),
  * the same graph with every edge weight set to 1 (equal weights),
  * weights from the DEM at p=1e-3.
If equal weights remove the failures, the weights are the cause; if failures remain, the decomposition is.
Output: results/nvidia_pymatching_weights.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymatching

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.nvidia import nvidia_circuit, nvidia_fault_model  # noqa: E402

d = 5
circ = nvidia_circuit(d, 0.003)
fm = nvidia_fault_model(circ)
N = fm.num_faults
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)


def from_dem(p):
    dem = nvidia_circuit(d, p).detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


def equal_weights(m):
    e = pymatching.Matching()
    for u, v, a in m.edges():
        if v is None:
            e.add_boundary_edge(u, fault_ids=a["fault_ids"], weight=1.0, merge_strategy="smallest-weight")
        else:
            e.add_edge(u, v, fault_ids=a["fault_ids"], weight=1.0, merge_strategy="smallest-weight")
    return e


m3 = from_dem(0.003)
decs = {"weights_p3e-3": m3, "equal_weights": equal_weights(m3), "weights_p1e-3": from_dem(0.001)}
ref = set(map(tuple, json.load(open(ROOT / "results/nvidia_d5_pairs.json"))["PyMatching"]))
bad = {k: [] for k in decs}
t0 = time.time()
I, J = np.triu_indices(N, 1)
B = 200_000
for s0 in range(0, len(I), B):
    idx = np.stack([I[s0:s0 + B], J[s0:s0 + B]], 1)
    s = np.bitwise_xor.reduce(Ht[idx], 1).astype(np.uint8)
    y = np.bitwise_xor.reduce(Lt[idx], 1).astype(bool)
    for k, m in decs.items():
        nd = m.num_detectors
        assert not s[:, nd:].any()  # detectors with no edge never fire
        pr = m.decode_batch(s[:, :nd]).astype(bool).reshape(len(idx), -1)[:, :1]
        bad[k] += idx[np.any(pr != y, 1)].tolist()
res = {"N": int(N), "pairs": int(len(I)), "seconds": round(time.time() - t0, 1)}
for k, v in bad.items():
    sv = set(map(tuple, v))
    res[k] = {"failing_pairs": len(sv), "in_certified_588": len(sv & ref),
              "true_no_flip": int(sum(1 for a, b in sv if not (Lt[a, 0] ^ Lt[b, 0])))}
print(json.dumps(res, indent=1))
json.dump(res, open(ROOT / "results/nvidia_pymatching_weights.json", "w"), indent=1)
