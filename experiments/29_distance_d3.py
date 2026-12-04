"""Exact check for the uniform d=3 circuit: no undetectable logical error of 1 or 2 faults.
(24_exact_distance.py covers w_max >= 4.) Output: results/exact_distance_uniform_d3_w2.json."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

fm = fault_model(surface_code_circuit(3, 1e-3))
H, L = fm.H.T.astype(bool), fm.L[0].astype(bool)
single = int(np.sum(~H.any(1) & L))
pair = 0
for i in range(len(H)):
    same = np.all(H[i + 1:] == H[i], 1)
    pair += int(np.sum(same & (L[i + 1:] != L[i])))
res = {"N": int(len(H)), "logical_size1": single, "logical_size2": pair,
       "result": "PROVEN: no undetectable logical error of size <= 2" if single == pair == 0 else "found"}
print(res)
json.dump(res, open(ROOT / "results/exact_distance_uniform_d3_w2.json", "w"), indent=1)
