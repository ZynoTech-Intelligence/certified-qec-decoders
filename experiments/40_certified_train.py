"""Certified training vs attack-only training of Lange et al.'s published GNN (phase 3).

Same fine-tuning recipe as 34_adv_finetune.py (BCE on the logit, Adam lr 1e-5, fresh Stim data at
p = 1..5e-3 every step with empty syndromes skipped; this standard batch is the replay of normal data).
Each step adds HARD_B examples drawn uniformly from the hard set, loss weight LAM.

Arms
  certified : before training and after every round, EXHAUSTIVELY enumerate all singles and all pairs
              (the certificate). Every failing set found is added to the hard set (which only grows).
              Stop as soon as the certificate shows 0 failing singles and 0 failing pairs (d_eff >= 3
              at d=5, i.e. the code's t-error guarantee for t=2; at d=7 this certifies w <= 2 only).
  attack    : the hard set is built only from the annealing attack (4e5 calls, w=2). Training stops when
              the attack finds no failing pair (the attacker's "looks robust" signal), or at MAX_ROUNDS.
              The exact certificate is still run after every round for evaluation only (never trained on).
  plain     : control (phase 4). Same loop and replay data, but NO hard set: plain fine-tuning on normal data
              only for exactly --max_rounds rounds. The certificate is run after every round for evaluation
              only. Every round model is kept so held-out LER can be measured at a matched step count.
Rounds: STEPS training steps, then the certificate (and, for attack, the attack). Seeds change torch init
order of hard batches, Stim sampler seeds and attack seeds; the start model is always the released weights.
Held-out LER (seed 777, never used in training) at p = 1..4e-3, paired with the original, at the end.
Checkpoints: results/certtrain/d{d}_{arm}_s{seed}/ckpt.pt (every ~3 min, also inside the enumeration)
and log.json (atomic). Final: log.json with "done": true and model_final.pt.
Usage: 40_certified_train.py --d 5 --arm certified --seed 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import annealing_attack  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import FastLangeDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--arm", default="certified")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--max_rounds", type=int, default=12)
ap.add_argument("--std_b", type=int, default=1000)
ap.add_argument("--hard_b", type=int, default=100)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--enum_b", type=int, default=8192)
ap.add_argument("--eval_scale", type=float, default=1.0)
ap.add_argument("--min_rounds", type=int, default=0)  # certified and attack arms: keep training (still against the hard set) until this many rounds AND the certificate passes
a = ap.parse_args()
D = a.d
TRAIN_P = [1e-3, 2e-3, 3e-3, 4e-3, 5e-3]
EVAL = [(1e-3, int(2_000_000 * a.eval_scale)), (2e-3, int(1_000_000 * a.eval_scale)),
        (3e-3, int(1_000_000 * a.eval_scale)), (4e-3, int(1_000_000 * a.eval_scale))]
DIR = ROOT / f"results/certtrain/d{D}_{a.arm}{'_min' + str(a.min_rounds) if a.min_rounds else ''}_s{a.seed}"
DIR.mkdir(parents=True, exist_ok=True)
CK, LOG = DIR / "ckpt.pt", DIR / "log.json"


def save_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 2**30 > 0.8 else "cpu"
torch.manual_seed(a.seed)
W = ROOT / f"external/lange_models/d{D}_d_t_{D}.pt"
net = FastLangeDecoder(W, D, D, dev)
fm = fault_model(surface_code_circuit(D, 1e-3))
N = fm.num_faults
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
opt = torch.optim.Adam(net.model.parameters(), lr=a.lr)
log = json.load(open(LOG)) if LOG.exists() else {"args": vars(a), "device": dev, "rounds": [], "hard": None}
state = {"round": 0, "step": 0, "phase": "init", "enum_i": 0, "enum_bad": [], "wall": 0.0, "train_sec": 0.0,
         "enum_sec": 0.0, "attack_sec": 0.0}
if CK.exists():
    ck = torch.load(CK, map_location=dev, weights_only=False)
    net.model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
    print("resumed", {k: v for k, v in state.items() if k != "enum_bad"}, flush=True)
rs = np.random.default_rng([a.seed, 11, state["round"], state["step"]])
samplers = {p: surface_code_circuit(D, p).compile_detector_sampler(
    seed=int(1_000_003 * a.seed + 7919 * state["round"] + state["step"] + i)) for i, p in enumerate(TRAIN_P)}
t_ck = time.time()
t_wall0 = time.time() - state["wall"]


def ckpt():
    global t_ck
    state["wall"] = time.time() - t_wall0
    tmp = str(CK) + ".tmp"
    torch.save({"model": net.model.state_dict(), "opt": opt.state_dict(), "state": state}, tmp)
    os.replace(tmp, CK)
    save_json(log, LOG)
    t_ck = time.time()


def certify():
    """Exhaustive: all singles, then all pairs in row order; resumable via state['enum_i'] (row index)."""
    net.model.eval()
    t0 = time.time()
    with torch.no_grad():
        if state["enum_i"] == 0:
            s = Ht.astype(bool)
            y = Lt[:, 0].astype(bool)
            bad1 = np.flatnonzero(net.decode_numpy(s)[:, 0] != y)
            state["enum_bad"] = [[int(i)] for i in bad1]
            state["enum_i"] = 1
        i = state["enum_i"] - 1
        while i < N - 1:
            rows, cols = [], []
            n = 0
            j = i
            while j < N - 1 and n < a.enum_b * 16:
                c = np.arange(j + 1, N)
                rows.append(np.full(len(c), j)); cols.append(c); n += len(c); j += 1
            P = np.stack([np.concatenate(rows), np.concatenate(cols)], 1)
            s = (Ht[P[:, 0]] ^ Ht[P[:, 1]]).astype(bool)
            y = (Lt[P[:, 0], 0] ^ Lt[P[:, 1], 0]).astype(bool)
            bad = net.logits_numpy(s, batch=a.enum_b)[:, 0] > 0
            bad = bad != y
            state["enum_bad"] += P[bad].tolist()
            i = j
            state["enum_i"] = i + 1
            if time.time() - t_ck > 180:
                state["enum_sec"] += time.time() - t0; t0 = time.time()
                ckpt()
    state["enum_sec"] += time.time() - t0
    out = list(state["enum_bad"])
    state["enum_i"] = 0
    state["enum_bad"] = []
    return out


def attack(r):
    t0 = time.time()
    rng = np.random.default_rng([a.seed, 4000, r])
    with torch.no_grad():
        found, _ = annealing_attack(fm, lambda s: net.logits_numpy(s, batch=4096), 2, 400_000, rng)
    state["attack_sec"] += time.time() - t0
    return sorted(tuple(map(int, x)) for x in found)


def logits_train(det):
    x, ei, b, ea = net._graphs(det.astype(np.uint8))
    return net.model(x, ei, b, ea)[:, 0]


def train_round():
    net.model.train()
    hard = log["hard"]
    t0 = time.time()
    while state["step"] < a.steps:
        dets, ys = [], []
        for p in TRAIN_P:
            det, obs = samplers[p].sample(a.std_b // len(TRAIN_P), separate_observables=True)
            keep = det.any(1)
            dets.append(det[keep]); ys.append(obs[keep, 0])
        det, y = np.concatenate(dets), np.concatenate(ys)
        loss = F.binary_cross_entropy_with_logits(logits_train(det), torch.tensor(y, dtype=torch.float32, device=dev))
        tot = loss
        if hard:
            pick = [hard[k] for k in rs.integers(0, len(hard), a.hard_b)]
            hs = np.zeros((a.hard_b, Ht.shape[1]), np.uint8); hy = np.zeros(a.hard_b, np.uint8)
            for k, st in enumerate(pick):
                for f in st:
                    hs[k] ^= Ht[f]; hy[k] ^= Lt[f, 0]
            lh = F.binary_cross_entropy_with_logits(logits_train(hs.astype(bool)),
                                                    torch.tensor(hy, dtype=torch.float32, device=dev))
            tot = loss + a.lam * lh
        opt.zero_grad(); tot.backward(); opt.step()
        state["step"] += 1
        if state["step"] % 500 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] round {state['round']} step {state['step']} loss {loss.item():.4f}",
                  flush=True)
        if time.time() - t_ck > 180:
            state["train_sec"] += time.time() - t0; t0 = time.time()
            ckpt()
    state["train_sec"] += time.time() - t0


print("device", dev, vars(a), flush=True)
# ---- round 0: certificate of the original model (and, for attack, the attack's starting hard set) ----
if state["phase"] == "init":
    bad = certify()
    rec = {"round": 0, "cert_fail_w1": sum(len(x) == 1 for x in bad), "cert_fail_w2": sum(len(x) == 2 for x in bad)}
    if a.arm == "certified":
        log["hard"] = bad
    elif a.arm == "plain":
        log["hard"] = []
    else:
        found = attack(0)
        rec["attack_found"] = len(found)
        log["hard"] = [list(x) for x in found]
    rec["hard_size"] = len(log["hard"])
    log["rounds"].append(rec)
    print("ROUND 0", rec, flush=True)
    state["phase"] = "train"
    ckpt()

while state["phase"] != "final":
    last = log["rounds"][-1]
    stop_c = a.arm == "certified" and last["cert_fail_w1"] + last["cert_fail_w2"] == 0 and last["round"] > 0 \
        and last["round"] >= a.min_rounds
    stop_a = a.arm == "attack" and last["round"] > 0 and last["attack_found"] == 0 and last["round"] >= a.min_rounds
    if stop_c or stop_a or state["round"] >= a.max_rounds:
        log["stop_reason"] = "certificate passed" if stop_c else ("attack found nothing" if stop_a else "max rounds")
        state["phase"] = "final"; ckpt(); break
    if state["phase"] == "train":
        train_round()
        state["phase"] = "cert"; ckpt()
    if state["phase"] == "cert":
        bad = certify()
        r = state["round"] + 1
        rec = {"round": r, "cert_fail_w1": sum(len(x) == 1 for x in bad), "cert_fail_w2": sum(len(x) == 2 for x in bad),
               "cert_sets": bad[:200]}
        hs = {tuple(x) for x in log["hard"]}
        if a.arm == "certified":
            new = [x for x in bad if tuple(x) not in hs]
        elif a.arm == "plain":
            new = []
        else:
            found = attack(r)
            rec["attack_found"] = len(found)
            bs = {tuple(x) for x in bad}
            rec["attack_found_true_in_cert"] = sum(tuple(x) in bs for x in found)
            new = [list(x) for x in found if tuple(x) not in hs]
        log["hard"] += new
        rec["hard_size"] = len(log["hard"])
        rec["wall_sec"] = time.time() - t_wall0
        log["rounds"].append(rec)
        print("ROUND", {k: v for k, v in rec.items() if k != "cert_sets"}, flush=True)
        torch.save(net.model.state_dict(), DIR / f"model_round{r}.pt")
        state["round"] = r; state["step"] = 0; state["phase"] = "train"
        ckpt()

if "ler" not in log:
    ref = FastLangeDecoder(W, D, D, dev)
    net.model.eval()
    ler = {}
    with torch.no_grad():
        for p, n in EVAL:
            smp = surface_code_circuit(D, p).compile_detector_sampler(seed=777)
            A = []; B = []
            for c in range(0, n, 200_000):
                det, obs = smp.sample(min(200_000, n - c), separate_observables=True)
                A.append(ref.decode_numpy(det)[:, 0] != obs[:, 0]); B.append(net.decode_numpy(det)[:, 0] != obs[:, 0])
            A, B = np.concatenate(A), np.concatenate(B)
            ler[str(p)] = {"shots": n, "orig_fail": int(A.sum()), "ft_fail": int(B.sum()),
                           "orig_only": int((A & ~B).sum()), "ft_only": int((~A & B).sum())}
            print("LER", p, ler[str(p)], flush=True)
    log["ler"] = ler
    log["rounds_trained"] = state["round"]
    log["wall_sec_total"] = time.time() - t_wall0
    log["train_sec"], log["enum_sec"], log["attack_sec"] = state["train_sec"], state["enum_sec"], state["attack_sec"]
    torch.save(net.model.state_dict(), DIR / "model_final.pt")
    log["done"] = True
    ckpt()
    for f in ([] if a.arm == "plain" else DIR.glob("model_round*.pt")):
        if f.name != f"model_round{state['round']}.pt":
            f.unlink()
print("DONE", flush=True)
