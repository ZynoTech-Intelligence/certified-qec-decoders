"""LER(p) down to low p via the failure spectrum.

LER(p) = sum_w P(|e| = w; p) * f_w,  f_w = Pr(fail | |e| = w).
P(|e|=w; p) is exact (Poisson-binomial over fault priors at p).
f_w is measured by sampling fault sets of weight w with probability ~ prod of priors
(weights don't change shape with p, since all priors scale ~linearly in p).
For w <= 2 at d=5,7 the plain-GNN f_w is exact from the certificate.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard import build_table, guarded  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--M", type=int, default=100_000)
ap.add_argument("--wmax", type=int, default=9)
ap.add_argument("--wlist", type=int, nargs="*", default=None)
ap.add_argument("--tag", default="")
a = ap.parse_args()
d, t = a.d, (a.d - 1) // 2
rng = np.random.default_rng(3)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
c0 = surface_code_circuit(d, 0.001)
fm = fault_model(c0)
m = pymatching.Matching.from_detector_error_model(c0.detector_error_model(decompose_errors=True))
gd = Guard3(fm, verbose=False).wrap(dec.decode_numpy) if t == 3 else guarded(build_table(fm, t), dec.decode_numpy)
decs = {"MWPM": lambda s: m.decode_batch(s).astype(bool), "GNN": dec.decode_numpy, "GNN+guard": gd}
q = fm.p / fm.p.sum()
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
f = {k: {} for k in decs}
for w in (a.wlist or range(1, a.wmax + 1)):
    sets = np.stack([rng.choice(fm.num_faults, w, replace=False, p=q) for _ in range(a.M)])
    s = np.bitwise_xor.reduce(Ht[sets], 1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[sets], 1).astype(bool)
    for k, fn in decs.items():
        f[k][w] = float(np.mean(np.any(fn(s) != y, 1)))
    print(f"w={w}: " + "  ".join(f"{k} f={f[k][w]:.2e}" for k in decs), flush=True)


def pw(p):
    pr = fault_model(surface_code_circuit(d, p)).p
    dist = np.zeros(a.wmax + 2)
    dist[0] = 1.0
    for x in pr:  # Poisson-binomial DP, truncated
        dist[1:] = dist[1:] * (1 - x) + dist[:-1] * x
        dist[0] *= (1 - x)
    return dist


if a.wlist:
    json.dump({"f": f, "M": a.M}, open(ROOT / f"results/spectrum_lange_d{d}{a.tag}.json", "w"), indent=1)
    sys.exit()
rows = []
for p in [1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3]:
    P = pw(p)
    r = {"p": p, **{k: float(sum(P[w] * f[k][w] for w in f[k])) for k in decs}}
    rows.append(r)
    print(f"p={p:.0e}: " + "  ".join(f"{k} {r[k]:.2e}" for k in decs), flush=True)
json.dump({"f": f, "rows": rows, "M": a.M}, open(ROOT / f"results/spectrum_lange_d{d}{a.tag}.json", "w"), indent=1)
