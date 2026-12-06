"""Exhaustive effective-distance certificate for NVIDIA's Ising pre-decoder (+ PyMatching),
on NVIDIA's own memory-Z circuit. Also certifies plain PyMatching on the same DEM for reference.

Usage: python experiments/10_certify_nvidia.py --d 5 --w_max 2 --model fast
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.certify import certify, num_patterns  # noqa: E402
from qecrobust.nvidia import nvidia_fault_model as fault_model  # noqa: E402
from qecrobust.nvidia import NvidiaDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--p", type=float, default=0.003)
ap.add_argument("--w_max", type=int, default=2)
ap.add_argument("--models", nargs="+", default=["fast"])
ap.add_argument("--out", default=None)  # phase 3: separate file for the p=1e-3 matcher weights
a = ap.parse_args()

out = {}
for m in a.models:
    dec = NvidiaDecoder(a.d, a.p, model=m, batch=2048)
    fm = fault_model(dec.circuit)
    t0 = time.time()
    r = certify(fm, dec.decode_numpy, a.w_max, batch=20_000)
    print(f"d={a.d} N={fm.num_faults} patterns={num_patterns(fm.num_faults, a.w_max):,} "
          f"model={m}: {r.summary()}  ({time.time()-t0:.0f}s)", flush=True)
    print("  example failing fault sets:", {w: r.examples[w][:5] for w in r.examples}, flush=True)
    out[m] = {"total": r.total, "failures": r.failures,
              "examples": {k: [list(map(int, e)) for e in v] for k, v in r.examples.items()}}
pm = certify(fm, lambda s: dec.matcher.decode_batch(s).astype(bool), a.w_max, batch=200_000)
print(f"  PyMatching only (same DEM): {pm.summary()}", flush=True)
out["pymatching"] = {"total": pm.total, "failures": pm.failures}
out["meta"] = {"d": a.d, "p": a.p, "rounds": a.d, "basis": "Z", "code_rotation": "XV",
               "num_faults": fm.num_faults, "nvidia_commit": "8eaf5797cf578e770af631ca422f79dc2d71a6ca"}
json.dump(out, open(ROOT / "results" / (a.out or f"cert_nvidia_d{a.d}.json"), "w"), indent=1)
