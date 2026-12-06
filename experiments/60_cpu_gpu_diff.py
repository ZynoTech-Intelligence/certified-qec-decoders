"""Phase 4: per-stratum GNN failure counts, CPU per-set flags (49_strat_flags.py) vs CUDA run (44_stratified_certified.py).
Same fault sets. w=3,4 come from the 44 lists, so they agree by construction. Output: results/cpu_gpu_strat_diff.json"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
TARGET = {3: 30_000_000, 4: 30_000_000, 5: 8_000_000, 6: 3_000_000, 7: 1_000_000, 8: 400_000, 9: 200_000, 10: 200_000}
chunks = [(w, k) for k in range(150) for w, t in TARGET.items() if k < max(1, t // 200_000)]
out = {}
for tag in ("s0", "s1", "s2"):
    M = np.load(ROOT / f"results/strat_flags/{tag}.npz")
    sj = json.load(open(ROOT / f"results/stratified_d7_cert_{tag}.json"))
    out[tag] = {}
    for w in TARGET:
        cpu = int(sum(len(M[f"gnn_{w}_{k}"]) for (ww, k) in chunks if ww == w))
        gpu = int(sj["strata"][str(w)]["0.0002"]["n_fail"]["GNN"])
        out[tag][str(w)] = {"cpu": cpu, "cuda": gpu, "rel_diff": (cpu - gpu) / gpu if gpu else 0.0}
    print(tag, {w: (v["cpu"], v["cuda"]) for w, v in out[tag].items()})
json.dump(out, open(ROOT / "results/cpu_gpu_strat_diff.json", "w"), indent=1)
print("max |rel diff|", max(abs(v["rel_diff"]) for t in out.values() for v in t.values()))
