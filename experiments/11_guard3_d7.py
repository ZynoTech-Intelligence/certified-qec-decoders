"""d=7: exact t=3 guard on Lange's GNN.
(1) sanity: guard alone (net = always-wrong) must be correct on random fault sets of weight <= 3;
(2) annealing attack at weight 3 on plain GNN vs guarded GNN;
(3) LER cost on samples.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import annealing_attack, random_attack  # noqa: E402
from qecrobust.certify import certify  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

d = 7
rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
fm = fault_model(surface_code_circuit(d, 0.003))
t0 = time.time()
g = Guard3(fm)
print(f"table {len(g.T):,} syndromes built in {time.time()-t0:.0f}s", flush=True)

# (1) guard alone with an adversarial net that always answers wrong-ish (flip of 'no flip')
always_flip = lambda s: np.ones((len(s), fm.L.shape[0]), bool)  # noqa: E731
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
for w in (1, 2, 3):
    sets = np.stack([rng.choice(fm.num_faults, w, replace=False) for _ in range(100_000)])
    s = np.bitwise_xor.reduce(Ht[sets], 1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[sets], 1).astype(bool)
    bad = np.any(g.wrap(always_flip)(s) != y, 1).sum()
    print(f"guard-only check w={w}: {bad}/100000 wrong (must be 0)", flush=True)

# (2) attacks at weight 3
B = 200_000
for name, net in [("plain GNN", dec), ("guarded GNN", None)]:
    if net is None:
        logits = lambda s: np.where(g.wrap(dec.decode_numpy)(s), 10.0, -10.0)  # noqa: E731
        decn = g.wrap(dec.decode_numpy)
    else:
        logits, decn = dec.logits_numpy, dec.decode_numpy
    fa, _ = annealing_attack(fm, logits, 3, B, rng)
    fr, _ = random_attack(fm, decn, 3, B, rng)
    print(f"w=3 attacks on {name} ({B} calls each): anneal {len(fa)} failing sets, random {len(fr)}", flush=True)

# (3) LER cost
for p in (0.001, 0.002, 0.003):
    c = surface_code_circuit(d, p)
    det, obs = c.compile_detector_sampler(seed=5).sample(500_000, separate_observables=True)
    gn = np.mean(np.any(dec.decode_numpy(det) != obs, 1))
    gg = np.mean(np.any(g.wrap(dec.decode_numpy)(det) != obs, 1))
    print(f"p={p}: GNN {gn:.2e} | guarded(t=3) {gg:.2e}", flush=True)
