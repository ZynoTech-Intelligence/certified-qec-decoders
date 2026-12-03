"""Collect failing fault triples of Lange's d=7 GNN by annealing (several seeds), verify each, save."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import annealing_attack  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

d = 7
dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, "cuda" if torch.cuda.is_available() else "cpu")
fm = fault_model(surface_code_circuit(d, 0.001))
found = set()
for seed in range(5):
    f, _ = annealing_attack(fm, dec.logits_numpy, 3, 400_000, np.random.default_rng(100 + seed))
    found |= f
    print(f"seed {seed}: total distinct failing triples {len(found)}", flush=True)
T = np.array(sorted(found))
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
s = np.bitwise_xor.reduce(Ht[T], 1).astype(bool)
y = np.bitwise_xor.reduce(Lt[T], 1).astype(bool)
ok = np.any(dec.decode_numpy(s) != y, 1)
print("verified failing:", int(ok.sum()), "of", len(T))
json.dump(T[ok].tolist(), open(ROOT / "results/triples_lange_d7.json", "w"))
