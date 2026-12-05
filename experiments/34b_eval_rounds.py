"""Held-out LER (seed 777, same shots as 34_adv_finetune.py) of the fine-tuned checkpoints whose pair
certificate was clean (rounds 3, 5, 7: no failing single or pair, so d_eff = 3 = t+1), paired with the
original weights. Output results/adv_finetune_rounds_ler.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import surface_code_circuit  # noqa: E402
from qecrobust.lange import FastLangeDecoder  # noqa: E402

EVAL = [(1e-3, 2_000_000), (2e-3, 1_000_000), (3e-3, 1_000_000), (4e-3, 1_000_000)]
dev = "cuda" if torch.cuda.is_available() else "cpu"
W = ROOT / "external/lange_models/d5_d_t_5.pt"
ref = FastLangeDecoder(W, 5, 5, dev)
out = {}
nets = {}
for r in (3, 5, 7):
    n = FastLangeDecoder(W, 5, 5, dev)
    n.model.load_state_dict(torch.load(ROOT / f"results/adv_finetune/model_round{r}.pt", map_location=dev))
    n.model.eval()
    nets[r] = n
for p, N in EVAL:
    smp = surface_code_circuit(5, p).compile_detector_sampler(seed=777)
    A = []; B = {r: [] for r in nets}
    for _ in range(0, N, 200_000):
        det, obs = smp.sample(200_000, separate_observables=True)
        A.append(ref.decode_numpy(det)[:, 0] != obs[:, 0])
        for r, n in nets.items():
            B[r].append(n.decode_numpy(det)[:, 0] != obs[:, 0])
    A = np.concatenate(A)
    out[str(p)] = {"shots": N, "orig_fail": int(A.sum())}
    for r in nets:
        b = np.concatenate(B[r])
        out[str(p)][f"round{r}"] = {"fail": int(b.sum()), "orig_only": int((A & ~b).sum()), "ft_only": int((~A & b).sum())}
    print(p, out[str(p)], flush=True)
json.dump(out, open(ROOT / "results/adv_finetune_rounds_ler.json", "w"), indent=1)
print("DONE")
