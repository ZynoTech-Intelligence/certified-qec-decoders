"""Adversarial fine-tuning of Lange et al.'s published d=5 GNN (reviewer Q7).

Training recipe follows Lange et al. (PRR 2025, Sec. III and App. A): binary cross-entropy on the logit,
Adam, fresh Stim data every step (no reuse), an even mix of p = 1,2,3,4,5 x 1e-3, empty syndromes
skipped. We start from the released weights with the final learning rate of their schedule (1e-5).
Hard examples: the fault sets the decoder gets wrong (syndrome + true flip). Each step adds a batch of
HARD_B hard examples to the standard batch, and their mean loss is added with weight LAMBDA, so each
hard example weighs about STD_B / HARD_B * LAMBDA times a standard one.
Loop (ROUNDS times): fine-tune STEPS steps -> annealing attack on pairs (4e5 calls, new seed each round)
-> add verified failures found by the attack to the hard set. The hard set starts with the 27 known
failing pairs. After every round we also run the exact certificate on all 1,677 singles and 1,405,326
pairs (evaluation only: certificate failures are NOT added to training unless the attack found them).
Held-out LER (seed 777, never used for training) at p = 1,2,3,4 x 1e-3 before and after, on the same
shots, with paired counts. Checkpoint every ~3 minutes and after each round (atomic):
results/adv_finetune/ckpt.pt and results/adv_finetune/log.json. Final: results/adv_finetune.json and
results/adv_finetune/gnn_d5_adv.pt.
Usage: 34_adv_finetune.py [--arm attack|allpairs]
  attack   : hard set = 27 known pairs + attack finds (main arm)
  allpairs : hard set = all 1,405,326 pairs and all singles (reviewer's "train on all low-weight sets")
"""
import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import _fails, annealing_attack  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import FastLangeDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="attack")
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--std_b", type=int, default=1000)
ap.add_argument("--hard_b", type=int, default=100)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--max_hours", type=float, default=8.0)
a = ap.parse_args()
D = 5
TRAIN_P = [1e-3, 2e-3, 3e-3, 4e-3, 5e-3]
EVAL = [(1e-3, 2_000_000), (2e-3, 1_000_000), (3e-3, 1_000_000), (4e-3, 1_000_000)]
DIR = ROOT / f"results/adv_finetune{'' if a.arm == 'attack' else '_' + a.arm}"
DIR.mkdir(exist_ok=True)
CK, LOG = DIR / "ckpt.pt", DIR / "log.json"


def save_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def save_ckpt(obj):
    tmp = str(CK) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, CK)


dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 2**30 > 0.8 else "cpu"
print("device", dev, "arm", a.arm, flush=True)
W = ROOT / "external/lange_models/d5_d_t_5.pt"
net = FastLangeDecoder(W, D, D, dev)            # trained copy
ref = FastLangeDecoder(W, D, D, dev)            # frozen original, for paired evaluation
fm = fault_model(surface_code_circuit(D, 1e-3))
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
samplers = {p: surface_code_circuit(D, p).compile_detector_sampler(seed=1000 + i) for i, p in enumerate(TRAIN_P)}
opt = torch.optim.Adam(net.model.parameters(), lr=a.lr)
log = json.load(open(LOG)) if LOG.exists() else {"args": vars(a), "rounds": [], "hard_sets": []}
state = {"round": 0, "step": 0, "train_sec": 0.0}
if CK.exists():
    ck = torch.load(CK, map_location=dev, weights_only=False)
    net.model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
    for i, p in enumerate(TRAIN_P):  # fresh data after a restart (no reuse anyway)
        samplers[p] = surface_code_circuit(D, p).compile_detector_sampler(seed=5000 + 97 * state["round"] + state["step"] + i)
    print("resumed", state, flush=True)
P_ALL = None
if a.arm == "allpairs":
    P_ALL = np.array(list(combinations(range(fm.num_faults), 2)))
    hard = None
else:
    hard = [tuple(x) for x in log["hard_sets"]] or None
    if hard is None:
        P = np.array(list(combinations(range(fm.num_faults), 2)))
        bad = []
        for i in range(0, len(P), 200_000):
            idx = P[i:i + 200_000]
            bad += [tuple(map(int, r)) for r in idx[_fails(fm, ref.decode_numpy, idx)]]
        hard = bad
        log["hard_sets"] = [list(x) for x in hard]
        log["initial_known_pairs"] = len(hard)
        save_json(log, LOG)
    print("initial hard set", len(hard), flush=True)


def logits_train(det):
    x, ei, b, ea = net._graphs(det.astype(np.uint8))
    return net.model(x, ei, b, ea)[:, 0]


def certify():
    net.model.eval()
    out = {"w1": int(_fails(fm, net.decode_numpy, np.arange(fm.num_faults)[:, None]).sum())}
    P = np.array(list(combinations(range(fm.num_faults), 2)))
    bad = []
    for i in range(0, len(P), 200_000):
        idx = P[i:i + 200_000]
        bad += [list(map(int, r)) for r in idx[_fails(fm, net.decode_numpy, idx)]]
    out["w2"] = len(bad)
    out["w2_sets"] = bad
    return out


def eval_ler(model_dec, tag):
    res = {}
    for p, n in EVAL:
        smp = surface_code_circuit(D, p).compile_detector_sampler(seed=777)
        f = 0
        fails = []
        for c in range(0, n, 200_000):
            det, obs = smp.sample(200_000, separate_observables=True)
            fl = model_dec(det)[:, 0] != obs[:, 0]
            fails.append(fl)
        fl = np.concatenate(fails)
        res[str(p)] = fl
    return res


t_last = time.time()
while state["round"] < a.rounds and state.get("train_sec", 0) < a.max_hours * 3600:
    t_round = time.time()
    net.model.train()
    while state["step"] < a.steps:
        dets, ys = [], []
        for p in TRAIN_P:
            det, obs = samplers[p].sample(a.std_b // len(TRAIN_P), separate_observables=True)
            keep = det.any(1)
            dets.append(det[keep]); ys.append(obs[keep, 0])
        det, y = np.concatenate(dets), np.concatenate(ys)
        z = logits_train(det)
        loss = F.binary_cross_entropy_with_logits(z, torch.tensor(y, dtype=torch.float32, device=dev))
        if a.arm == "allpairs":
            idx = P_ALL[np.random.randint(0, len(P_ALL), a.hard_b)]
        else:
            idx = np.array(hard)[np.random.randint(0, len(hard), a.hard_b)]
        hs = np.bitwise_xor.reduce(Ht[idx], 1).astype(bool)
        hy = np.bitwise_xor.reduce(Lt[idx], 1)[:, 0]
        zh = logits_train(hs)
        loss_h = F.binary_cross_entropy_with_logits(zh, torch.tensor(hy, dtype=torch.float32, device=dev))
        tot = loss + a.lam * loss_h
        opt.zero_grad(); tot.backward(); opt.step()
        state["step"] += 1
        if state["step"] % 500 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] round {state['round']} step {state['step']} loss {loss.item():.4f} "
                  f"hard {loss_h.item():.4f}", flush=True)
        if time.time() - t_last > 180:
            state["train_sec"] = state.get("train_sec", 0) + time.time() - t_round; t_round = time.time()
            save_ckpt({"model": net.model.state_dict(), "opt": opt.state_dict(), "state": state})
            t_last = time.time()
    state["train_sec"] = state.get("train_sec", 0) + time.time() - t_round
    # ---- end of round: certify, attack, grow hard set ----
    net.model.eval()
    cert = certify()
    rng = np.random.default_rng(4000 + state["round"])
    found, calls = annealing_attack(fm, lambda s: net.logits_numpy(s, batch=4096), 2, 400_000, rng)
    found = {tuple(map(int, x)) for x in found}
    new = sorted(found - set(hard)) if hard is not None else sorted(found)
    if hard is not None:
        hard += new
        log["hard_sets"] = [list(x) for x in hard]
    rec = {"round": state["round"] + 1, "steps_total": (state["round"] + 1) * a.steps, "cert_w1": cert["w1"],
           "cert_w2": cert["w2"], "cert_w2_sets": cert["w2_sets"], "attack_found": len(found),
           "attack_new": len(new), "hard_size": len(hard) if hard is not None else None,
           "orig_pairs_still_failing": len(set(map(tuple, cert["w2_sets"])) & set(map(tuple, log.get("hard_sets", [])[:27])))
           if hard is not None else None}
    log["rounds"].append(rec)
    print(f"ROUND {rec['round']}: cert singles {cert['w1']}, pairs {cert['w2']}; attack found {len(found)} "
          f"(new {len(new)}); hard set {rec['hard_size']}", flush=True)
    state["round"] += 1
    state["step"] = 0
    save_json(log, LOG)
    save_ckpt({"model": net.model.state_dict(), "opt": opt.state_dict(), "state": state})
    torch.save(net.model.state_dict(), DIR / f"model_round{state['round']}.pt")

# ---- final held-out LER, paired with the original ----
if "ler" not in log:
    net.model.eval()
    fa = eval_ler(ref.decode_numpy, "orig")
    fb = eval_ler(net.decode_numpy, "ft")
    ler = {}
    for p, n in EVAL:
        A, B = fa[str(p)], fb[str(p)]
        ler[str(p)] = {"shots": n, "orig_fail": int(A.sum()), "ft_fail": int(B.sum()),
                       "orig_only": int((A & ~B).sum()), "ft_only": int((~A & B).sum())}
        print(f"p={p:g}: original {A.sum()} fails, fine-tuned {B.sum()} (discordant {ler[str(p)]['orig_only']}/"
              f"{ler[str(p)]['ft_only']}) of {n}", flush=True)
    log["ler"] = ler
    save_json(log, LOG)
torch.save(net.model.state_dict(), DIR / "gnn_d5_adv.pt")
save_json(log, ROOT / f"results/adv_finetune{'' if a.arm == 'attack' else '_' + a.arm}.json")
print("DONE", flush=True)
