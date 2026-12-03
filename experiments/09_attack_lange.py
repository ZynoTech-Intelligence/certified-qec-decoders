"""Can black-box attacks find Lange's rare certified failures? d=5, w=2, truth = 27 pairs."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import annealing_attack, random_attack  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

d = 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
fm = fault_model(surface_code_circuit(d, 0.004))
truth = {tuple(p) for p in json.load(open(ROOT / "results/floor_lange_d5.json"))["pairs"]}
for B in [20_000, 100_000, 400_000]:
    for name, fn in [("random", lambda r: random_attack(fm, dec.decode_numpy, 2, B, r)),
                     ("anneal", lambda r: annealing_attack(fm, dec.logits_numpy, 2, B, r))]:
        got = [fn(np.random.default_rng(k))[0] for k in range(3)]
        n = [len(g & truth) for g in got]
        print(f"budget {B:>7}: {name:6s} true failures found {n} of {len(truth)} (3 trials); "
              f"exhaustive needs 1,405,326 calls", flush=True)
