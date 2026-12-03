"""All fault pairs on NVIDIA's circuit at distance d: failing sets of PyMatching, Fast, Accurate.

Crash-safe: work is split by the first fault index i (pairs (i, j>i)). Every ~5 minutes the
failing pairs found so far and the next i are written to results/nvidia_d{d}_pairs_ckpt.json
(atomic write). Re-running resumes from the checkpoint. The guarded decoders are not run:
for pairs the guard's answer is correct by Theorem 1, so their failure count is 0 by proof.
Usage: python experiments/17_nvidia_overlap_d.py 7
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.nvidia import NvidiaDecoder, nvidia_fault_model  # noqa: E402

d = int(sys.argv[1]) if len(sys.argv) > 1 else 7
p = 0.003
ckpt = ROOT / f"results/nvidia_d{d}_pairs_ckpt.json"
decs = {m: NvidiaDecoder(d, p, model=m) for m in ("fast", "accurate")}
fm = nvidia_fault_model(decs["fast"].circuit)
N = fm.num_faults
fns = {"PyMatching": lambda s: decs["fast"].matcher.decode_batch(s).astype(bool),
       "Fast": decs["fast"].decode_numpy, "Accurate": decs["accurate"].decode_numpy}
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)

state = {"d": d, "N": N, "next_i": 0, "checked": 0, "bad": {k: [] for k in fns}}
if ckpt.exists():
    state = json.load(open(ckpt))
    print(f"resuming at i={state['next_i']} ({state['checked']:,} pairs done)", flush=True)


def save():
    tmp = ckpt.with_suffix(".tmp")
    json.dump(state, open(tmp, "w"))
    os.replace(tmp, ckpt)


t_last = time.time()
B = 20000
i = state["next_i"]
while i < N - 1:
    rows = []
    while i < N - 1 and sum(len(r) for r in rows) < B:
        j = np.arange(i + 1, N)
        rows.append(np.stack([np.full(len(j), i), j], 1))
        i += 1
    idx = np.concatenate(rows)
    s = np.bitwise_xor.reduce(Ht[idx], 1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[idx], 1).astype(bool)
    for k, f in fns.items():
        state["bad"][k] += idx[np.any(f(s) != y, 1)].tolist()
    state["checked"] += len(idx)
    state["next_i"] = i
    if time.time() - t_last > 300:
        save()
        t_last = time.time()
        print(f"i={i}/{N} checked {state['checked']:,} "
              + " ".join(f"{k}={len(v)}" for k, v in state["bad"].items()), flush=True)
save()
bad = {k: {tuple(x) for x in v} for k, v in state["bad"].items()}
print(f"DONE d={d} N={N} pairs={state['checked']:,}")
for k in fns:
    print(f"{k:12s} fails {len(bad[k])} pairs")
for m in ("Fast", "Accurate"):
    print(f"{m}: only-neural {len(bad[m] - bad['PyMatching'])}, shared {len(bad[m] & bad['PyMatching'])}, "
          f"fixed-vs-PyMatching {len(bad['PyMatching'] - bad[m])}")
json.dump({k: sorted(map(list, v)) for k, v in bad.items()}, open(ROOT / f"results/nvidia_d{d}_pairs.json", "w"))
