"""Exhaustive effective-distance certificate for Lange et al.'s published GNN, plain and guarded."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.certify import certify  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard import build_table, guarded  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--w_max", type=int, default=2)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dec = LangeDecoder(ROOT / f"external/lange_models/d{a.d}_d_t_{a.d}.pt", a.d, a.d, dev)
fm = fault_model(surface_code_circuit(a.d, 0.004))
t = (a.d - 1) // 2
t0 = time.time()
r = certify(fm, dec.decode_numpy, a.w_max, batch=50_000)
print(f"d={a.d} N={fm.num_faults} t={t}  Lange-GNN: {r.summary()}  ({time.time()-t0:.0f}s)", flush=True)
print("  example failing fault sets:", {w: r.examples[w][:5] for w in r.examples}, flush=True)
g = certify(fm, guarded(build_table(fm, min(t, a.w_max)), dec.decode_numpy), a.w_max, batch=50_000)
print(f"  Guarded: {g.summary()}", flush=True)
out = ROOT / "results" / f"cert_lange_d{a.d}.json"
json.dump({"plain": {"total": r.total, "failures": r.failures, "examples": {k: [list(map(int, e)) for e in v] for k, v in r.examples.items()}},
           "guarded": {"total": g.total, "failures": g.failures}}, open(out, "w"), indent=1)
