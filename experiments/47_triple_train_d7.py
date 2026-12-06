"""Triple stage of certified training at d=7 (phase 3). NOT a certificate: triples (3.6e10) cannot be enumerated.

Starts from a pair-certified d=7 GNN (results/certtrain/d7_certified_s{seed}/model_final.pt). Each round:
  1. find failing triples of the CURRENT model from
     (a) the 1,132 known failing triples of the released model (results/triples_lange_d7_all.json), re-checked,
     (b) annealing on the margin, w=3, 400,000 calls (new seed per round),
     (c) 2,000,000 triples drawn from the exact conditional law at p0=2e-4 (sampler of 31_stratified_d7.py);
     every failure found is added to the hard set (which also holds all pairs ever failed in the pair stage);
  2. evaluate: a SEPARATE 3,000,000 conditional triples (fixed seed, same for every round and model) give the
     sampled triple failure rate phi_3 with a 95% Wilson interval;
  3. train 2,000 steps: Lange's recipe with fresh i.i.d. data (replay) + 100 hard sets per step.
After ROUNDS rounds: re-enumerate all 6,023 singles and 18,135,253 pairs; if any fails, add them and train
another round (at most 3 extra), so the final model keeps the pair certificate. Then a final evaluation of
known triples / sampled phi_3 and held-out LER (seed 777, as 40_*). Round 0 = evaluation of the start model.
Checkpoints every ~3 min (resumable): results/triptrain/d7_s{seed}/ckpt.pt, log.json; final model_final.pt.
Usage: 47_triple_train_d7.py --seed 0 [--rounds 4]
"""
import argparse
import importlib.util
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

spec = importlib.util.spec_from_file_location("s31", ROOT / "experiments/31_stratified_d7.py")
s31 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s31)

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--n_train_sample", type=int, default=2_000_000)
ap.add_argument("--n_eval", type=int, default=3_000_000)
a = ap.parse_args()
D = 7
TRAIN_P = [1e-3, 2e-3, 3e-3, 4e-3, 5e-3]
DIR = ROOT / f"results/triptrain/d7_s{a.seed}"
DIR.mkdir(parents=True, exist_ok=True)
CK, LOG = DIR / "ckpt.pt", DIR / "log.json"
dev = "cuda"
torch.manual_seed(100 + a.seed)
W = ROOT / "external/lange_models/d7_d_t_7.pt"
net = FastLangeDecoder(W, D, D, dev)
fm = fault_model(surface_code_circuit(D, 2e-4))
N = fm.num_faults
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
r0 = fm.p / (1 - fm.p)
E0 = s31.esp_suffix(r0, 3)
known = np.array(json.load(open(ROOT / "results/triples_lange_d7_all.json")))
opt = torch.optim.Adam(net.model.parameters(), lr=1e-5)


def save_json(o, p):
    t = str(p) + ".tmp"; json.dump(o, open(t, "w")); os.replace(t, p)


if CK.exists():
    ck = torch.load(CK, map_location=dev, weights_only=False)
    net.model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
    log = json.load(open(LOG))
    print("resumed", state, flush=True)
else:
    src = ROOT / f"results/certtrain/d7_certified_s{a.seed}"
    net.model.load_state_dict(torch.load(src / "model_final.pt", map_location=dev))
    log = {"args": vars(a), "start": str(src), "rounds": [], "hard": json.load(open(src / "log.json"))["hard"]}
    state = {"round": 0, "phase": "find", "step": 0, "extra": 0, "enum_i": 0, "enum_bad": []}
samplers = {p: surface_code_circuit(D, p).compile_detector_sampler(seed=int(9_000_000 + 1000 * a.seed + 37 * state["round"] + state["step"] + i))
            for i, p in enumerate(TRAIN_P)}
rs = np.random.default_rng([a.seed, 47, state["round"], state["step"]])
t_ck = time.time()


def ckpt():
    global t_ck
    t = str(CK) + ".tmp"
    torch.save({"model": net.model.state_dict(), "opt": opt.state_dict(), "state": state}, t); os.replace(t, CK)
    save_json(log, LOG); t_ck = time.time()


def fails(T):
    out = np.zeros(len(T), bool)
    with torch.no_grad():
        for i in range(0, len(T), 200_000):
            S = T[i:i + 200_000]
            s = np.bitwise_xor.reduce(Ht[S], 1).astype(bool)
            y = np.bitwise_xor.reduce(Lt[S], 1)[:, 0].astype(bool)
            out[i:i + len(S)] = (net.logits_numpy(s, batch=4096)[:, 0] > 0) != y
    return out


def cond_triples(n, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([np.sort(s31.sample_cond(E0, 3, min(200_000, n - i), rng), 1) for i in range(0, n, 200_000)])


def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), c + h]


def evaluate():
    net.model.eval()
    kf = int(fails(known).sum())
    ev = cond_triples(a.n_eval, [777, 3])
    k = int(fails(ev).sum())
    return {"known_failing": kf, "known_total": len(known), "eval_fail": k, "eval_n": a.n_eval,
            "phi3": k / a.n_eval, "phi3_ci": wilson(k, a.n_eval)}


def find(r):
    net.model.eval()
    found = set()
    kb = known[fails(known)]
    found |= {tuple(map(int, x)) for x in kb}
    with torch.no_grad():
        fa, _ = annealing_attack(fm, lambda s: net.logits_numpy(s, batch=4096), 3, 400_000, np.random.default_rng([a.seed, 47, r]))
    fa = {tuple(sorted(map(int, x))) for x in fa}
    tr = cond_triples(a.n_train_sample, [a.seed, 4747, r])
    fr = {tuple(map(int, x)) for x in tr[fails(tr)]}
    found |= fa | fr
    return found, {"known": len(kb), "anneal": len(fa), "random_sample_fail": len(fr), "random_sample_n": a.n_train_sample}


def logits_train(det):
    x, ei, b, ea = net._graphs(det.astype(np.uint8))
    return net.model(x, ei, b, ea)[:, 0]


def train():
    net.model.train()
    hard = log["hard"]
    while state["step"] < a.steps:
        dets, ys = [], []
        for p in TRAIN_P:
            det, obs = samplers[p].sample(200, separate_observables=True)
            keep = det.any(1); dets.append(det[keep]); ys.append(obs[keep, 0])
        det, y = np.concatenate(dets), np.concatenate(ys)
        loss = F.binary_cross_entropy_with_logits(logits_train(det), torch.tensor(y, dtype=torch.float32, device=dev))
        pick = [hard[k] for k in rs.integers(0, len(hard), 100)]
        hs = np.zeros((100, Ht.shape[1]), np.uint8); hy = np.zeros(100, np.uint8)
        for k, stt in enumerate(pick):
            for f in stt:
                hs[k] ^= Ht[f]; hy[k] ^= Lt[f, 0]
        lh = F.binary_cross_entropy_with_logits(logits_train(hs.astype(bool)), torch.tensor(hy, dtype=torch.float32, device=dev))
        opt.zero_grad(); (loss + lh).backward(); opt.step()
        state["step"] += 1
        if state["step"] % 500 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] round {state['round']} step {state['step']} loss {loss.item():.4f} hard {lh.item():.4f}", flush=True)
        if time.time() - t_ck > 180:
            ckpt()


def certify_pairs():
    net.model.eval()
    with torch.no_grad():
        if state["enum_i"] == 0:
            bad1 = np.flatnonzero((net.logits_numpy(Ht.astype(bool), batch=8192)[:, 0] > 0) != Lt[:, 0].astype(bool))
            state["enum_bad"] = [[int(i)] for i in bad1]; state["enum_i"] = 1
        i = state["enum_i"] - 1
        while i < N - 1:
            rows, cols, n, j = [], [], 0, i
            while j < N - 1 and n < 131072:
                c = np.arange(j + 1, N); rows.append(np.full(len(c), j)); cols.append(c); n += len(c); j += 1
            P = np.stack([np.concatenate(rows), np.concatenate(cols)], 1)
            s = (Ht[P[:, 0]] ^ Ht[P[:, 1]]).astype(bool); y = (Lt[P[:, 0], 0] ^ Lt[P[:, 1], 0]).astype(bool)
            bad = (net.logits_numpy(s, batch=8192)[:, 0] > 0) != y
            state["enum_bad"] += P[bad].tolist(); i = j; state["enum_i"] = i + 1
            if time.time() - t_ck > 180:
                ckpt()
    out = state["enum_bad"]; state["enum_i"] = 0; state["enum_bad"] = []
    return out


t0 = time.time()
while True:
    if state["phase"] == "find":
        rec = {"round": state["round"], **evaluate()}
        if state["round"] < a.rounds:
            found, src = find(state["round"])
            hs = {tuple(x) for x in log["hard"]}
            new = [list(x) for x in sorted(found) if x not in hs]
            log["hard"] += new
            rec.update({"found": src, "new_hard": len(new), "hard_size": len(log["hard"])})
        rec["wall_min"] = (time.time() - t0) / 60
        log["rounds"].append(rec); print("ROUND", rec, flush=True)
        if state["round"] >= a.rounds:
            state["phase"] = "pairs"
        else:
            state["phase"] = "train"
        ckpt()
    if state["phase"] == "train":
        train(); state["round"] += 1; state["step"] = 0; state["phase"] = "find"; ckpt()
        continue
    if state["phase"] == "pairs":
        bad = certify_pairs()
        log.setdefault("pair_certs", []).append({"fail_w1": sum(len(x) == 1 for x in bad), "fail_w2": sum(len(x) == 2 for x in bad), "sets": bad[:200]})
        print("PAIR CERT", log["pair_certs"][-1], flush=True)
        if bad and state["extra"] < 3:
            hs = {tuple(x) for x in log["hard"]}
            log["hard"] += [x for x in bad if tuple(x) not in hs]
            state["extra"] += 1; state["phase"] = "extra"; ckpt()
        else:
            state["phase"] = "final"; ckpt()
    if state["phase"] == "extra":
        train(); state["step"] = 0; state["phase"] = "pairs"; ckpt(); continue
    if state["phase"] == "final":
        break
if "ler" not in log:
    log["final_eval"] = evaluate()
    ref = FastLangeDecoder(W, D, D, dev); net.model.eval(); ler = {}
    with torch.no_grad():
        for p, n in [(1e-3, 2_000_000), (2e-3, 1_000_000), (3e-3, 1_000_000), (4e-3, 1_000_000)]:
            smp = surface_code_circuit(D, p).compile_detector_sampler(seed=777); A = []; B = []
            for c in range(0, n, 200_000):
                det, obs = smp.sample(200_000, separate_observables=True)
                A.append(ref.decode_numpy(det)[:, 0] != obs[:, 0]); B.append(net.decode_numpy(det)[:, 0] != obs[:, 0])
            A, B = np.concatenate(A), np.concatenate(B)
            ler[str(p)] = {"shots": n, "orig_fail": int(A.sum()), "ft_fail": int(B.sum()), "orig_only": int((A & ~B).sum()), "ft_only": int((~A & B).sum())}
            print("LER", p, ler[str(p)], flush=True)
    log["ler"] = ler
    torch.save(net.model.state_dict(), DIR / "model_final.pt")
    log["done"] = True; log["wall_min_total"] = (time.time() - t0) / 60
    ckpt()
print("DONE", flush=True)
