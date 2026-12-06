"""Held-out LER of d=5 plain fine-tuning at the step count of the matching certified run (phase 4).
For seed s, the certified run (40, --arm certified, same seed, hence same replay data) stopped after R_s rounds;
the plain run keeps every round model, so model_round{R_s}.pt has the same number of steps and data.
Same held-out shots and paired McNemar counts as 40 (Stim seed 777). Output: results/plain_matched_ler.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import surface_code_circuit
from qecrobust.lange import FastLangeDecoder
D = 5
EVAL = [(1e-3, 2_000_000), (2e-3, 1_000_000), (3e-3, 1_000_000), (4e-3, 1_000_000)]
dev = "cuda" if torch.cuda.is_available() else "cpu"
W = ROOT / f"external/lange_models/d{D}_d_t_{D}.pt"
outp = ROOT / "results/plain_matched_ler.json"
out = json.load(open(outp)) if outp.exists() else {}
ref = FastLangeDecoder(W, D, D, dev)
for s in range(5):
    if str(s) in out:
        continue
    R = json.load(open(ROOT / f"results/certtrain/d5_certified_s{s}/log.json"))["rounds_trained"]
    pl = json.load(open(ROOT / f"results/certtrain/d5_plain_s{s}/log.json"))
    net = FastLangeDecoder(W, D, D, dev)
    net.model.load_state_dict(torch.load(ROOT / f"results/certtrain/d5_plain_s{s}/model_round{R}.pt", map_location=dev))
    net.model.eval()
    rec = {"round": R, "cert_fail": pl["rounds"][R]["cert_fail_w1"] + pl["rounds"][R]["cert_fail_w2"], "ler": {}}
    with torch.no_grad():
        for p, n in EVAL:
            smp = surface_code_circuit(D, p).compile_detector_sampler(seed=777)
            A, B = [], []
            for c in range(0, n, 200_000):
                det, obs = smp.sample(min(200_000, n - c), separate_observables=True)
                A.append(ref.decode_numpy(det)[:, 0] != obs[:, 0]); B.append(net.decode_numpy(det)[:, 0] != obs[:, 0])
            A, B = np.concatenate(A), np.concatenate(B)
            rec["ler"][str(p)] = {"shots": n, "orig_fail": int(A.sum()), "ft_fail": int(B.sum()),
                                  "orig_only": int((A & ~B).sum()), "ft_only": int((~A & B).sum())}
    out[str(s)] = rec
    print(s, rec, flush=True)
    json.dump(out, open(outp, "w"), indent=1)
