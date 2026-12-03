"""Combine the sampled failure spectrum with the EXACT weight-2 failure mass from the certificates.

f_2(GNN) = sum over certified failing pairs of q_i q_j / sum over all pairs of q_i q_j
(q = fault priors normalised; conditional law of a weight-2 fault set). Exact, no sampling.
Then LER_corrected(p) = LER_sampled(p) + P(|e|=2; p) * f_2.  Guarded f_2 = 0 (certified).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

out = {}
for d in (5, 7):
    sp = json.load(open(ROOT / f"results/spectrum_lange_d{d}.json"))
    pairs = np.array(json.load(open(ROOT / f"results/floor_lange_d{d}.json"))["pairs"])
    q = fault_model(surface_code_circuit(d, 0.001)).p
    q = q / q.sum()
    f2 = float(np.sum(q[pairs[:, 0]] * q[pairs[:, 1]]) / ((q.sum() ** 2 - np.sum(q ** 2)) / 2))
    rows = []
    for r in sp["rows"]:
        pr = fault_model(surface_code_circuit(d, r["p"])).p
        dist = np.zeros(4); dist[0] = 1
        for x in pr:
            dist[1:] = dist[1:] * (1 - x) + dist[:-1] * x
            dist[0] *= 1 - x
        r2 = dict(r, GNN=r["GNN"] + dist[2] * f2, floor=dist[2] * f2)
        rows.append(r2)
        print(f"d={d} p={r['p']:.0e}: MWPM {r['MWPM']:.2e}  GNN {r2['GNN']:.2e} (floor {r2['floor']:.2e})  "
              f"guarded {r['GNN+guard']:.2e}  GNN/MWPM {r2['GNN']/max(r['MWPM'],1e-300):.2f}", flush=True)
    out[d] = dict(f2=f2, rows=rows)
    print(f"d={d}: exact f_2 = {f2:.3e}")
json.dump(out, open(ROOT / "results/ler_curves_corrected.json", "w"), indent=1)
