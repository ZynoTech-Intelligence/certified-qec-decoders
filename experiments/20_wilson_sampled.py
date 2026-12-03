"""95% Wilson intervals for every directly sampled logical error rate quoted in the paper.
Counts are rate x shots from the existing logs and JSON files (no new sampling)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), c + h


rows = []
def add(tag, rate, n):
    k = round(rate * n)
    lo, hi = wilson(k, n)
    rows.append(dict(item=tag, rate=rate, shots=n, errors=k, lo=lo, hi=hi))
    print(f"{tag:45s} {rate:.3e} ({k}/{n})  [{lo:.2e}, {hi:.2e}]")

# Lange d=5 validation, 1e5 shots (logs/validate_lange_d5.log)
for p, g, m in [(0.001, 4e-5, 1.2e-4), (0.002, 6.1e-4, 1.13e-3), (0.003, 1.97e-3, 3.71e-3),
                (0.004, 4.42e-3, 7.09e-3), (0.005, 9.08e-3, 1.406e-2)]:
    add(f"lange_val d5 p={p} GNN", g, 100_000); add(f"lange_val d5 p={p} MWPM", m, 100_000)
add("lange_val d3 p=0.003 GNN", 4.95e-3, 100_000); add("lange_val d3 p=0.003 MWPM", 6.40e-3, 100_000)
# NVIDIA validation, 1e5 shots (logs/validate_nvidia.log)
for tag, r in [("nv d5 Fast", 4.06e-3), ("nv d5 Accurate", 3.28e-3), ("nv d5 PyMatching", 5.12e-3),
               ("nv d7 Fast", 2.33e-3), ("nv d7 Accurate", 1.36e-3), ("nv d7 PyMatching", 2.69e-3)]:
    add(tag, r, 100_000)
for d in (5, 7):
    for r in json.load(open(ROOT / f"results/floor_lange_d{d}.json"))["rows"]:
        for k in ("mwpm", "gnn", "guarded"):
            add(f"floor d{d} p={r['p']} {k}", r[k], r["shots"])
for r in json.load(open(ROOT / "results/nvidia_guard_cost_d5.json")):
    for k in ("PyMatching", "PyMatching+guard", "Fast", "Fast+guard", "Accurate", "Accurate+guard"):
        add(f"nvguard d5 p={r['p']} {k}", r[k], r["shots"])
for p, r in [(0.001, 8.0e-6), (0.002, 1.40e-4)]:
    add(f"guard3 d7 p={p} GNN and GNN+guard3", r, 500_000)
json.dump(rows, open(ROOT / "results/wilson_sampled.json", "w"), indent=1)
