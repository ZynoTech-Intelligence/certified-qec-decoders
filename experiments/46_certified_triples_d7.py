"""Triples on the certified d=7 GNN (phase 3): does certified training on pairs push failures to triples?

Same searches as for the original model: annealing on the logit margin (w=3, 400,000 calls) and uniform
random search (400,000 calls), seeds 100-102, run on the original released d=7 GNN and on each certified
model (results/certtrain/d7_certified_s*/model_final.pt). Both use the batched k-NN port. Every failure is
verified with one more call. Also: how many of the 1,132 known failing triples of the original still fail.
Output: results/certified_triples_d7.json (merged per model, resumable).
Usage: 46_certified_triples_d7.py [name ...]  (names: original, s0, s1, s2)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import annealing_attack, random_attack  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import FastLangeDecoder  # noqa: E402

d = 7
dev = "cuda" if torch.cuda.is_available() else "cpu"
fm = fault_model(surface_code_circuit(d, 0.001))
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
W = ROOT / "external/lange_models/d7_d_t_7.pt"
outf = ROOT / "results/certified_triples_d7.json"
out = json.load(open(outf)) if outf.exists() else {}
known = np.array(json.load(open(ROOT / "results/triples_lange_d7_all.json")))
names = sys.argv[1:] or (["original"] + [p.parent.name.split("_")[-1] for p in
                                         sorted((ROOT / "results/certtrain").glob("d7_certified_s*/model_final.pt"))]
                         + ["trip_" + p.parent.name.split("_")[-1] for p in sorted((ROOT / "results/triptrain").glob("d7_s*/model_final.pt"))])
for name in names:
    if name in out:
        continue
    dec = FastLangeDecoder(W, d, d, dev)
    if name != "original":
        mp = (ROOT / f"results/triptrain/d7_{name[5:]}/model_final.pt" if name.startswith("trip_")
              else ROOT / f"results/certtrain/d7_certified_{name}/model_final.pt")
        dec.model.load_state_dict(torch.load(mp, map_location=dev))
    dec.model.eval()
    res = {"anneal": [], "random": []}
    allf = set()

    def fails(T):
        s = np.bitwise_xor.reduce(Ht[T], 1).astype(bool)
        y = np.bitwise_xor.reduce(Lt[T], 1).astype(bool)
        with torch.no_grad():
            return np.any(dec.decode_numpy(s) != y, 1)

    res["known_1132_still_failing"] = int(fails(known).sum())
    for seed in range(3):
        with torch.no_grad():
            fa, _ = annealing_attack(fm, lambda s: dec.logits_numpy(s, batch=4096), 3, 400_000, np.random.default_rng(100 + seed))
            fr, _ = random_attack(fm, dec.decode_numpy, 3, 400_000, np.random.default_rng(100 + seed))
        res["anneal"].append(len(fa)); res["random"].append(len(fr))
        allf |= set(map(tuple, fa)) | set(map(tuple, fr))
        print(name, seed, len(fa), len(fr), len(allf), flush=True)
    T = np.array(sorted(allf), dtype=int).reshape(-1, 3)
    res["distinct"] = len(T)
    res["verified_distinct"] = int(fails(T).sum()) if len(T) else 0
    out[name] = res
    json.dump(out, open(outf, "w"), indent=1)
print(json.dumps(out))
