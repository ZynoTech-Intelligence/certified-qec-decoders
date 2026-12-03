"""d=7 meet-in-the-middle guard against a truly adversarial network.

The network always returns the opposite of the true logical flip of the fault set that made the
syndrome. For random fault sets of size 1, 2, 3 (100,000 each, uniform), we count
  (a) queries where the guard's lookup found no explanation (so the network answered), and
  (b) wrong answers of the guarded decoder.
Prop. 3 predicts 0 and 0. Seed 0. Output: results/guard3_adversarial_d7.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402

d, M = 7, 100_000
rng = np.random.default_rng(0)
fm = fault_model(surface_code_circuit(d, 0.003))
t0 = time.time()
g = Guard3(fm, verbose=False)
print(f"table {len(g.T):,} keys in {time.time()-t0:.0f}s", flush=True)
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
out = {"d": d, "sets_per_size": M, "seed": 0, "net": "always the opposite of the true flip"}
for w in (1, 2, 3):
    sets = np.stack([rng.choice(fm.num_faults, w, replace=False) for _ in range(M)])
    s = np.bitwise_xor.reduce(Ht[sets], 1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[sets], 1).astype(bool)
    net = lambda s_, y=y: ~y  # noqa: E731  (the batch is passed in the same order)
    pred = g.wrap(net)(s)
    wrong = int(np.any(pred != y, 1).sum())
    misses = int(sum(g.lookup(row) is None for row in s))
    out[f"w{w}"] = {"guard_lookup_missed": misses, "wrong": wrong, "true_flip_1": int(y.sum())}
    print(f"w={w}: lookup missed {misses}/{M} (network answered), wrong {wrong}/{M}, "
          f"sets with true flip 1: {int(y.sum())}", flush=True)
json.dump(out, open(ROOT / "results/guard3_adversarial_d7.json", "w"), indent=1)
