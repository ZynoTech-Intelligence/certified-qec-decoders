"""Wall-clock cost per syndrome: guard lookup, Lange GNN, PyMatching (uniform noise, p=1e-3 shots).

Guard: t=2 full table at d=5 (Python dict), Guard3 meet-in-the-middle at d=7 (Python dict).
GNN: Lange published weights (our port "gnn", and the same model with a batched k-NN graph "gnnfast"), CPU and GPU, batch 1 and batch 1024 (per-syndrome time = batch time / batch).
MWPM: PyMatching decode() per shot (batch 1) and decode_batch over 1024.
Reports median and 99th percentile (per call, divided by batch size), plus table memory and build time.
This measures a Python implementation; it is not an optimised real-time decoder.
Output: results/timing.json
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard import build_table  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402
from qecrobust.lange import FastLangeDecoder, LangeDecoder  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "12")))
P = 1e-3
NB1, NB1024 = 2000, 40
out = {"p": P, "torch_threads": torch.get_num_threads(), "cpu": os.cpu_count(),
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
proc = psutil.Process()


def stats(ts, per):
    a = np.array(ts) / per * 1e6  # microseconds per syndrome
    return {"median_us": float(np.median(a)), "p99_us": float(np.percentile(a, 99)), "n_calls": len(a),
            "batch": per}


def rss():
    gc.collect()
    return proc.memory_info().rss


for d in (5, 7):
    t = (d - 1) // 2
    circ = surface_code_circuit(d, P)
    fm = fault_model(circ)
    det, obs = circ.compile_detector_sampler(seed=7).sample(NB1024 * 1024 + 5000, separate_observables=True)
    det = det[det.any(1)]  # non-empty syndromes only (empty ones are trivial for every decoder)
    r = {"N_faults": fm.num_faults, "n_det": fm.H.shape[0]}
    # ---- guard table build + memory
    m0 = rss(); t0 = time.perf_counter()
    if t == 2:
        table = build_table(fm, 2)
        look = lambda row: table.get(row.tobytes())  # noqa
        n_entries = len(table)
    else:
        g3 = Guard3(fm, verbose=False)
        look = g3.lookup
        n_entries = len(g3.T)
    r["table_build_s"] = time.perf_counter() - t0
    r["table_entries"] = n_entries
    r["table_rss_bytes"] = rss() - m0
    # ---- guard lookup alone, per syndrome
    ts, hits = [], 0
    for row in det[:20000]:
        a = time.perf_counter(); h = look(row); ts.append(time.perf_counter() - a); hits += h is not None
    r["guard_lookup"] = stats(ts, 1)
    r["guard_hit_rate"] = hits / 20000
    # ---- MWPM
    m = pymatching.Matching.from_detector_error_model(circ.detector_error_model(decompose_errors=True))
    ts = []
    for row in det[:NB1]:
        a = time.perf_counter(); m.decode(row); ts.append(time.perf_counter() - a)
    r["mwpm_b1"] = stats(ts, 1)
    ts = []
    for i in range(NB1024):
        b = det[i * 1024:(i + 1) * 1024]
        a = time.perf_counter(); m.decode_batch(b); ts.append(time.perf_counter() - a)
    r["mwpm_b1024"] = stats(ts, 1024)
    # ---- GNN on CPU and GPU
    for dev, cls, tag in [(dv, c, tg) for dv in ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
                          for c, tg in ((LangeDecoder, "gnn"), (FastLangeDecoder, "gnnfast"))]:
        dec = cls(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
        sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
        for row in det[:20]:
            dec.logits_numpy(row[None])  # warm-up
        ts = []
        for row in det[:NB1 if dev == "cuda" else 1000]:
            sync(); a = time.perf_counter(); dec.logits_numpy(row[None]); sync(); ts.append(time.perf_counter() - a)
        r[f"{tag}_{dev}_b1"] = stats(ts, 1)
        dec.logits_numpy(det[:1024], batch=1024)
        ts = []
        for i in range(NB1024 if dev == "cuda" else 10):
            b = det[i * 1024:(i + 1) * 1024]
            sync(); a = time.perf_counter(); dec.logits_numpy(b, batch=1024); sync(); ts.append(time.perf_counter() - a)
        r[f"{tag}_{dev}_b1024"] = stats(ts, 1024)
        del dec
        if dev == "cuda":
            torch.cuda.empty_cache()
    out[f"d{d}"] = r
    print(d, json.dumps(r, indent=1), flush=True)
    del look
    if t == 2:
        del table
    else:
        del g3
    gc.collect()
json.dump(out, open(ROOT / "results/timing.json", "w"), indent=1)
print("DONE")
