"""Validate the NVIDIA Ising pre-decoder wrapper: LER of pre-decoder + PyMatching vs plain
PyMatching on NVIDIA's own memory-Z circuit (uniform 25-param noise at p), same shots.

Usage: python experiments/10_validate_nvidia.py [--shots 100000] [--models fast accurate]
"""
import argparse
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qecrobust.nvidia import NvidiaDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shots", type=int, default=100_000)
ap.add_argument("--p", type=float, default=0.003)
ap.add_argument("--ds", type=int, nargs="+", default=[5, 7])
ap.add_argument("--models", nargs="+", default=["fast", "accurate"])
a = ap.parse_args()


def fmt(k, n):
    r = k / n
    return f"{r:.5f} +- {sqrt(r * (1 - r) / n):.5f} ({k}/{n})"


for d in a.ds:
    for m in a.models:
        dec = NvidiaDecoder(d, a.p, model=m, batch=1024)
        det, obs = dec.circuit.compile_detector_sampler(seed=1000 + d).sample(
            a.shots, separate_observables=True)
        t0 = time.time()
        k_nv = int(np.sum(dec.decode_numpy(det)[:, 0] != obs[:, 0]))
        t_nv = time.time() - t0
        k_pm = int(np.sum(dec.matcher.decode_batch(det)[:, 0] != obs[:, 0]))
        print(f"d={d} p={a.p} model={m} device={dec.device} n_det={det.shape[1]}\n"
              f"  NVIDIA pre-decoder+PM LER = {fmt(k_nv, a.shots)}  [{t_nv:.1f}s]\n"
              f"  PyMatching only      LER = {fmt(k_pm, a.shots)}", flush=True)
