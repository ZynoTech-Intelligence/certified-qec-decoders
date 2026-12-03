"""Determinism check of the GNN certificates.

Re-evaluates the logits of all 35 certified failing pairs of Lange's GNN (d=5, d=7) on the
GPU with batch sizes 1, 7 and the full list, and on the CPU in float32, and reports the
largest logit difference and whether any predicted flip changes. Also re-checks 20,000
random non-failing pairs per d on CPU vs GPU. Output: results/determinism.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

rng = np.random.default_rng(0)
out = {}
for d in (5, 7):
    fm = fault_model(surface_code_circuit(d, 0.004))
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    pairs = np.array(json.load(open(ROOT / f"results/floor_lange_d{d}.json"))["pairs"])
    rand = np.sort(np.stack([rng.choice(fm.num_faults, 2, replace=False) for _ in range(20_000)]), 1)
    res = {"failing_pairs": int(len(pairs))}
    for name, sets in (("failing", pairs), ("random", rand)):
        s = np.bitwise_xor.reduce(Ht[sets], 1).astype(bool)
        y = np.bitwise_xor.reduce(Lt[sets], 1)[:, 0].astype(bool)
        z = {}
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devs:
            dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
            for b in ((1, 7, 1024) if name == "failing" else (1024,)):
                z[f"{dev}_b{b}"] = dec.logits_numpy(s, batch=b).reshape(-1)
        ref = z["cpu_b1024"]
        res[name] = {
            "runs": list(z),
            "max_abs_logit_diff": float(max(np.max(np.abs(v - ref)) for v in z.values())),
            "prediction_changes": int(sum(np.sum((v > 0) != (ref > 0)) for v in z.values())),
            "wrong_in_every_run": int(np.sum(np.all([(v > 0) != y for v in z.values()], 0))),
        }
        print(d, name, res[name], flush=True)
    out[str(d)] = res
json.dump(out, open(ROOT / "results/determinism.json", "w"), indent=1)
