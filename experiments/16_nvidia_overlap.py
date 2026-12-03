"""d=5 NVIDIA circuit: full failing-pair sets of PyMatching, NVIDIA Fast, NVIDIA Accurate, and each + guard."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.guard import build_table, guarded  # noqa: E402
from qecrobust.nvidia import NvidiaDecoder, nvidia_fault_model  # noqa: E402

d, p = 5, 0.003
decs = {m: NvidiaDecoder(d, p, model=m) for m in ("fast", "accurate")}
fm = nvidia_fault_model(decs["fast"].circuit)
mw = lambda s: decs["fast"].matcher.decode_batch(s).astype(bool)  # noqa: E731
table = build_table(fm, 2)
fns = {"PyMatching": mw, "Fast": decs["fast"].decode_numpy, "Accurate": decs["accurate"].decode_numpy}
fns.update({k + "+guard": guarded(table, f) for k, f in list(fns.items())})
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
pairs = np.array(list(combinations(range(fm.num_faults), 2)))
bad = {k: set() for k in fns}
for i in range(0, len(pairs), 20000):
    idx = pairs[i:i + 20000]
    s = np.bitwise_xor.reduce(Ht[idx], 1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[idx], 1).astype(bool)
    for k, f in fns.items():
        bad[k] |= {tuple(r) for r in idx[np.any(f(s) != y, 1)]}
for k in fns:
    print(f"{k:16s} fails {len(bad[k])} pairs", flush=True)
for m in ("Fast", "Accurate"):
    print(f"{m}: only-neural {len(bad[m] - bad['PyMatching'])}, shared {len(bad[m] & bad['PyMatching'])}, "
          f"fixed-vs-PyMatching {len(bad['PyMatching'] - bad[m])}")
json.dump({k: sorted([list(map(int, x)) for x in v]) for k, v in bad.items()}, open(ROOT / "results/nvidia_d5_pairs.json", "w"))
