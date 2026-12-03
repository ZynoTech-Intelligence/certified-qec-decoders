"""LER of NVIDIA pre-decoders and PyMatching with and without the guard, d=5, NVIDIA noise model."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.guard import build_table, guarded  # noqa: E402
from qecrobust.nvidia import NvidiaDecoder, nvidia_fault_model  # noqa: E402

d, shots = 5, 500_000
rows = []
table = None
for p in (0.001, 0.002, 0.003):
    decs = {m: NvidiaDecoder(d, p, model=m) for m in ("fast", "accurate")}
    if table is None:
        table = build_table(nvidia_fault_model(decs["fast"].circuit), 2)
    det, obs = decs["fast"].circuit.compile_detector_sampler(seed=21).sample(shots, separate_observables=True)
    fns = {"PyMatching": lambda s: decs["fast"].matcher.decode_batch(s).astype(bool),
           "Fast": decs["fast"].decode_numpy, "Accurate": decs["accurate"].decode_numpy}
    r = {"p": p, "shots": shots}
    for k, f in fns.items():
        r[k] = float(np.mean(np.any(f(det) != obs, 1)))
        r[k + "+guard"] = float(np.mean(np.any(guarded(table, f)(det) != obs, 1)))
    rows.append(r)
    print(r, flush=True)
json.dump(rows, open(ROOT / "results/nvidia_guard_cost_d5.json", "w"), indent=1)
