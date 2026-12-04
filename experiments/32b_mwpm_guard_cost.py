"""LER and time of the matching-triggered guard (trigger C of 32_mwpm_guard.py) vs the table guard.
Lange GNN, uniform noise, d=5 (t=2 table) and d=7 (Guard3), p = 1e-3 and 2e-3, 500,000 shots each
(sampler seed 21). Same shots for all three decoders. Time: per non-empty syndrome, single calls, 5,000
syndromes at p=1e-3. Checkpoint per (d, p): results/mwpm_guard_cost.json (atomic).
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard import build_table  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402
from qecrobust.lange import FastLangeDecoder  # noqa: E402

spec = importlib.util.spec_from_file_location("g32", ROOT / "experiments/32_mwpm_guard.py")
g32 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g32)
OUT = ROOT / "results/mwpm_guard_cost.json"
res = json.load(open(OUT)) if OUT.exists() else {}
dev = "cuda" if torch.cuda.is_available() else "cpu"
for d in (5, 7):
    t = (d - 1) // 2
    c = surface_code_circuit(d, 1e-3)
    fm = fault_model(c)
    G = g32.MatchGuard(c.detector_error_model(decompose_errors=True), fm.H.shape[0], t, fm)
    if t == 2:
        tab = build_table(fm, 2)
        look = lambda row: (lambda h: None if h is None else int(h[0]))(tab.get(row.tobytes()))  # noqa
    else:
        look = Guard3(fm, verbose=False).lookup
    net = FastLangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
    if f"time_d{d}" not in res:
        det = c.compile_detector_sampler(seed=5).sample(20000)
        det = det[det.any(1)][:5000]
        ts = []
        for row in det:
            a = time.perf_counter(); G.run(row[None]); ts.append(time.perf_counter() - a)
        ts = np.array(ts) * 1e6
        res[f"time_d{d}"] = {"median_us": float(np.median(ts)), "p99_us": float(np.percentile(ts, 99))}
    for p in (1e-3, 2e-3):
        key = f"d{d}_p{p:g}"
        if key in res:
            continue
        det, obs = surface_code_circuit(d, p).compile_detector_sampler(seed=21).sample(500_000, separate_observables=True)
        y = obs[:, 0]
        z = net.decode_numpy(det)[:, 0]
        tg = z.copy()
        for i in np.flatnonzero(det.any(1)):
            h = look(det[i])
            if h is not None:
                tg[i] = bool(h & 1)
        o, fA, fC = G.run(det)
        mg = np.where(fC, o, z)
        res[key] = {"shots": 500_000, "gnn": int((z != y).sum()), "table_guard": int((tg != y).sum()),
                    "match_guard": int((mg != y).sum()), "match_fired": int(fC.sum()),
                    "match_vs_table_disagree": int((mg != tg).sum())}
        tmp = str(OUT) + ".tmp"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, OUT)
        print(key, res[key], flush=True)
tmp = str(OUT) + ".tmp"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, OUT)
print(json.dumps({k: v for k, v in res.items() if k.startswith("time")}))
print("DONE")
