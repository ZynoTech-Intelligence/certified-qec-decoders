"""Check that our wrapper reproduces Lange et al.'s published decoder: LER vs MWPM."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import surface_code_circuit  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--shots", type=int, default=100_000)
ap.add_argument("--ps", type=float, nargs="+", default=[0.001, 0.002, 0.003, 0.004, 0.005])
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dec = LangeDecoder(ROOT / f"external/lange_models/d{a.d}_d_t_{a.d}.pt", a.d, a.d, dev)
for p in a.ps:
    c = surface_code_circuit(a.d, p)
    det, obs = c.compile_detector_sampler(seed=7).sample(a.shots, separate_observables=True)
    t0 = time.time()
    g = np.any(dec.decode_numpy(det) != obs, 1)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    w = np.any(m.decode_batch(det).astype(bool) != obs, 1)
    print(f"d={a.d} p={p}: Lange-GNN LER {g.mean():.5f} | MWPM {w.mean():.5f} | "
          f"GNN-only-wrong {np.sum(g & ~w)} MWPM-only-wrong {np.sum(w & ~g)} ({time.time()-t0:.0f}s)", flush=True)
