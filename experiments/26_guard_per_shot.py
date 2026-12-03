"""Per-shot effect of the guard on Lange's GNN (uniform noise).

For each sampled shot we store whether the network fails, whether the guarded decoder fails,
and whether the guard changed the network's answer. A change can fix a network failure or
create a new one (possible in principle on shots with more than t faults).
d=5: full t=2 table; d=7: meet-in-the-middle t=3 guard. Sampler seed 11.
Checkpoints after every chunk of 100,000 shots to results/guard_per_shot.json (resumable).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard import build_table  # noqa: E402
from qecrobust.guard3 import Guard3  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

PLAN = {5: [(1e-3, 500_000), (2e-3, 500_000), (4e-3, 500_000)],
        7: [(2e-3, 200_000), (3e-3, 200_000)]}
CH = 100_000
out_path = ROOT / "results/guard_per_shot.json"
res = json.load(open(out_path)) if out_path.exists() else {}
dev = "cuda" if torch.cuda.is_available() else "cpu"
for d, plan in PLAN.items():
    dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
    fm = fault_model(surface_code_circuit(d, 0.003))
    if d == 5:
        table = build_table(fm, 2)
        lookup = lambda row: (lambda h: None if h is None else int(h[0]))(table.get(row.tobytes()))  # noqa
    else:
        g3 = Guard3(fm, verbose=False)
        lookup = g3.lookup
    for p, shots in plan:
        key = f"d{d}_p{p:g}"
        r = res.get(key, {"d": d, "p": p, "shots": 0, "net_fail": 0, "guard_fail": 0, "changed": 0,
                          "changed_fixed": 0, "changed_broke": 0, "guard_answered": 0})
        sampler = surface_code_circuit(d, p).compile_detector_sampler(seed=11)
        # skip chunks already done (the sampler is deterministic given the seed)
        for c in range(0, shots, CH):
            det, obs = sampler.sample(CH, separate_observables=True)
            if c < r["shots"]:
                continue
            y = obs[:, 0]
            net = dec.decode_numpy(det)[:, 0]
            gd = net.copy()
            for i, row in enumerate(det):
                h = lookup(row)
                if h is not None:
                    r["guard_answered"] += 1
                    gd[i] = bool(h & 1)
            ch = gd != net
            r["net_fail"] += int((net != y).sum())
            r["guard_fail"] += int((gd != y).sum())
            r["changed"] += int(ch.sum())
            r["changed_fixed"] += int((ch & (net != y)).sum())
            r["changed_broke"] += int((ch & (net == y)).sum())
            r["shots"] = c + CH
            res[key] = r
            json.dump(res, open(out_path, "w"), indent=1)
            print(key, r, flush=True)
