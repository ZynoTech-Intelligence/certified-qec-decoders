"""Does the all-pairs fine-tuned d=5 GNN now fail on triples? (review 8, Major 5)

Runs the same triple annealing (w=3, 400,000 calls, seeds 100-102) and random search (400,000 calls, same
seeds) on the original released d=5 GNN and on the all-pairs fine-tuned model after round 8.
Usage: 39_finetuned_triples.py [model ...] (default: both). Seeds 100-102 (a first run with 5 seeds was
stopped after 3 seeds of the original model for time; its log is logs/39_finetuned_triples_original.log).
Results for a model are merged into results/finetuned_triples_d5.json. Every found
failure is verified with one more decoder call. Output: results/finetuned_triples_d5.json.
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
from qecrobust.lange import LangeDecoder  # noqa: E402

d = 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
fm = fault_model(surface_code_circuit(d, 0.001))
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
W = ROOT / "external/lange_models/d5_d_t_5.pt"
outf = ROOT / "results/finetuned_triples_d5.json"
out = json.load(open(outf)) if outf.exists() else {}
MODELS = {"original": None, "allpairs_round8": ROOT / "results/adv_finetune_allpairs/model_round8.pt"}
for name, sd in ((k, MODELS[k]) for k in (sys.argv[1:] or list(MODELS))):
    dec = LangeDecoder(W, d, d, dev)
    if sd is not None:
        dec.model.load_state_dict(torch.load(sd, map_location=dev))
    res = {"anneal": [], "random": []}
    allf = set()
    for seed in range(3):
        fa, _ = annealing_attack(fm, dec.logits_numpy, 3, 400_000, np.random.default_rng(100 + seed))
        fr = random_attack(fm, dec.decode_numpy, 3, 400_000, np.random.default_rng(100 + seed))
        fr = fr[0] if isinstance(fr, tuple) else fr
        res["anneal"].append(len(fa)); res["random"].append(len(fr))
        allf |= set(map(tuple, fa)) | set(map(tuple, fr))
        print(name, seed, len(fa), len(fr), len(allf), flush=True)
    T = np.array(sorted(allf), dtype=int).reshape(-1, 3)
    if len(T):
        s = np.bitwise_xor.reduce(Ht[T], 1).astype(bool)
        y = np.bitwise_xor.reduce(Lt[T], 1).astype(bool)
        res["verified_distinct"] = int(np.any(dec.decode_numpy(s) != y, 1).sum())
    else:
        res["verified_distinct"] = 0
    res["distinct"] = len(T)
    out[name] = res
    json.dump(out, open(outf, "w"), indent=1)
print(json.dumps(out))
