"""Sanity check of the certifier: MWPM must correct every fault set of weight <= t.

Expected: no failures for w <= t = (d-1)//2; some failures at w = t+1 are normal.
"""
import sys
import time
from pathlib import Path

import pymatching

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qecrobust.certify import certify, num_patterns  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

for d in (3, 5):
    c = surface_code_circuit(d, p=0.001)
    fm = fault_model(c)
    matcher = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    t = (d - 1) // 2
    w_max = t + 1 if d == 3 else t
    t0 = time.time()
    res = certify(fm, lambda s: matcher.decode_batch(s).astype(bool), w_max)
    print(f"d={d} N={fm.num_faults} t={t} patterns={num_patterns(fm.num_faults, w_max):,} "
          f"time={time.time()-t0:.1f}s\n  {res.summary()}")
