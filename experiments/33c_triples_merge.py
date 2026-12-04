"""Merge the per-run failing triples of 33_attack_eval.py (10 annealing runs at d=7) into
results/triples_lange_d7_all.json and check them with MWPM and the t=3 guard."""
import json
import sys
from pathlib import Path

import numpy as np
import pymatching

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402

st = json.load(open(ROOT / "results/attack_eval.json"))
U = sorted({tuple(x) for v in st["triples_d7"].values() for x in v})
old = {tuple(x) for x in json.load(open(ROOT / "results/triples_lange_d7.json"))}
first5 = {tuple(x) for k, v in st["triples_d7"].items() if int(k) < 105 for x in v}
c = surface_code_circuit(7, 1e-3)
fm = fault_model(c)
T = np.array(U)
s = np.bitwise_xor.reduce(fm.H.T.astype(np.uint8)[T], 1).astype(bool)
y = np.bitwise_xor.reduce(fm.L.T.astype(np.uint8)[T], 1)[:, 0].astype(bool)
mw, mw_sets = {}, {}
for pw in (1.5e-4, 2e-4, 3e-4, 1e-3, 2e-3, 3e-3):  # PyMatching weights taken from the DEM at pw
    m = pymatching.Matching.from_detector_error_model(surface_code_circuit(7, pw).detector_error_model(decompose_errors=True))
    bad = np.flatnonzero(m.decode_batch(s)[:, 0].astype(bool) != y)
    mw[f"{pw:g}"] = int(len(bad)); mw_sets[f"{pw:g}"] = T[bad].tolist()
g = Guard3(fm, verbose=False)
gw = sum(int((g.lookup(r) & 1) != yy) for r, yy in zip(s, y))
res = {"n": len(U), "seeds_100_104_equal_old_594": first5 == old, "mwpm_fail_by_weight_p": mw, "mwpm_fail_sets": mw_sets, "guard_fail": gw}
print(res)
json.dump(U, open(ROOT / "results/triples_lange_d7_all.json", "w"))
json.dump(res, open(ROOT / "results/triples_lange_d7_all_check.json", "w"))
