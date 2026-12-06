"""Certified training of NVIDIA's released d=5 surface-code pre-decoder (phase 4, second architecture).

Pipeline under test: NVIDIA pre-decoder (Fast or Accurate, their released weights) + PyMatching on the
residual, exactly as in qecrobust.nvidia.NvidiaDecoder, on NVIDIA's own d=5, 5-round memory-Z circuit.
Matcher weights: DEM at p = 1e-3 (fixed). With these weights PyMatching ALONE decodes every single and
every pair of the DEM (results/nvidia_pymatching_weights.json), so the pipeline is correct on a fault set
whenever the pre-decoder outputs no correction at all.

Precision: the network is trained AND certified in fp32 on the GPU (released weights are fp16; we load
them and cast to fp32). The certificate of every round is the fp32 certificate. At the end the final model
is also cast back to fp16 and re-certified in fp16 autocast (the released inference mode); both reported.

Loss (no change to NVIDIA's code):
  * replay (normal data): batches from NVIDIA's own training generator (data.generator_torch,
    QCDataGeneratorTorch, measure basis Z, 25-parameter noise at p = 3e-3, their homological-equivalence
    labels), BCE-with-logits summed over outputs and averaged over the batch, as in their train.py.
    Their generator needs cuQuantum's DEM sampler; we replace only that sampler by an exact Bernoulli
    sampler over the same columns (e_j ~ Bern(p_j), frames = H e mod 2).
  * hard set (certified arm): every failing single/pair found by the exhaustive certificate; input is the
    pipeline's own trainX for that syndrome; target is "no correction" (all four output maps 0), which is
    correct by the matcher property above. Same BCE normalisation, weight LAM.
Arms: certified (stop when the fp32 certificate shows 0 failing singles and pairs), plain (no hard set,
fixed --max_rounds rounds; the certificate is run after every round for evaluation only).
Held-out: 2M shots at p=1e-3, 1M at 2e-3, 3e-3, 4e-3 (Stim sampler seed 777, NVIDIA circuit at p), original
(fp32) vs fine-tuned (fp32), paired.
Checkpoints: results/nvtrain/{model}_{arm}_s{seed}/ (ckpt.pt every ~3 min, log.json atomic).
Usage: 52_nvidia_certtrain.py --model fast --arm certified --seed 0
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
from qecrobust.nvidia import NvidiaDecoder, nvidia_circuit, nvidia_fault_model  # noqa: E402
from qec.noise_model import NoiseModel  # noqa: E402
import qec.surface_code.memory_circuit_torch as mct  # noqa: E402
from data.generator_torch import QCDataGeneratorTorch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="fast")
ap.add_argument("--arm", default="certified")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--max_rounds", type=int, default=10)
ap.add_argument("--std_b", type=int, default=256)
ap.add_argument("--hard_b", type=int, default=64)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--train_p", type=float, default=3e-3)
ap.add_argument("--tag", default="")
a = ap.parse_args()
D = 5
P_MATCH = 1e-3
EVAL = [(1e-3, 2_000_000), (2e-3, 1_000_000), (3e-3, 1_000_000), (4e-3, 1_000_000)]
DIR = ROOT / f"results/nvtrain/{a.model}_{a.arm}{a.tag}_s{a.seed}"
DIR.mkdir(parents=True, exist_ok=True)
CK, LOG = DIR / "ckpt.pt", DIR / "log.json"
dev = torch.device("cuda")
torch.manual_seed(a.seed)


def save_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def ds(H, p, B, device_id=None, seed=None):
    e = (torch.rand(B, H.shape[1], device=H.device) < p.to(H.device)).to(torch.float32)
    return (torch.matmul(e, H.to(torch.float32).T) % 2).to(torch.uint8)


mct.dem_sampling = ds


def fp32_decoder():
    dec = NvidiaDecoder(D, P_MATCH, model=a.model, device="cuda", batch=4096)
    dec.pipe.model.float()
    dec.pipe.enable_fp16 = False
    return dec


dec = fp32_decoder()
net = dec.pipe.model
fm = nvidia_fault_model(dec.circuit)
N = fm.num_faults
Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
gen = QCDataGeneratorTorch(distance=D, n_rounds=D, p_error=a.train_p, measure_basis="Z", device=dev,
                           noise_model=NoiseModel.from_single_p(a.train_p), code_rotation="XV")
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
log = json.load(open(LOG)) if LOG.exists() else {"args": vars(a), "precision": "fp32 train and certificate",
                                                  "matcher_p": P_MATCH, "N": N, "rounds": [], "hard": None}
state = {"round": 0, "step": 0, "phase": "init", "wall": 0.0, "train_sec": 0.0, "enum_sec": 0.0}
if CK.exists():
    ck = torch.load(CK, map_location=dev, weights_only=False)
    net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
    torch.set_rng_state(ck["rng"].cpu())
    print("resumed", state, flush=True)
rs = np.random.default_rng([a.seed, 52, state["round"], state["step"]])
t_ck = time.time()
t_wall0 = time.time() - state["wall"]


def ckpt():
    global t_ck
    state["wall"] = time.time() - t_wall0
    tmp = str(CK) + ".tmp"
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "state": state, "rng": torch.get_rng_state()},
               tmp)
    os.replace(tmp, CK)
    save_json(log, LOG)
    t_ck = time.time()


def certify(d):
    """Exhaustive singles + pairs through the full pipeline d. Returns list of failing sets."""
    d.pipe.eval()
    t0 = time.time()
    bad = []
    with torch.no_grad():
        f1 = np.flatnonzero(d.decode_numpy(Ht.astype(np.uint8))[:, 0] != Lt[:, 0].astype(bool))
        bad += [[int(i)] for i in f1]
        i = 0
        while i < N - 1:
            rows, cols, n, j = [], [], 0, i
            while j < N - 1 and n < 60_000:
                c = np.arange(j + 1, N)
                rows.append(np.full(len(c), j)); cols.append(c); n += len(c); j += 1
            P = np.stack([np.concatenate(rows), np.concatenate(cols)], 1)
            s = Ht[P[:, 0]] ^ Ht[P[:, 1]]
            y = (Lt[P[:, 0], 0] ^ Lt[P[:, 1], 0]).astype(bool)
            b = d.decode_numpy(s)[:, 0] != y
            bad += P[b].tolist()
            i = j
    state["enum_sec"] += time.time() - t0
    return bad


def trainx(dets_u8):
    x = torch.as_tensor(dets_u8, dtype=torch.uint8, device=dev)
    return dec.pipe._batch_to_trainx_and_syndromes(x)[0].to(torch.float32)


def train_round():
    net.train()
    hard = log["hard"]
    t0 = time.time()
    while state["step"] < a.steps:
        X, Y = gen.generate_batch(state["step"], a.std_b)
        out = net(X.to(dev, torch.float32))
        loss = F.binary_cross_entropy_with_logits(out, Y.to(dev, torch.float32), reduction="sum") / a.std_b
        tot = loss
        if hard:
            pick = [hard[k] for k in rs.integers(0, len(hard), a.hard_b)]
            hs = np.zeros((a.hard_b, Ht.shape[1]), np.uint8)
            for k, st in enumerate(pick):
                for f in st:
                    hs[k] ^= Ht[f]
            xh = trainx(hs)
            oh = net(xh)
            lh = F.binary_cross_entropy_with_logits(oh, torch.zeros_like(oh), reduction="sum") / a.hard_b
            tot = loss + a.lam * lh
        opt.zero_grad(); tot.backward(); opt.step()
        state["step"] += 1
        if state["step"] % 250 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] round {state['round']} step {state['step']} loss {loss.item():.4f}"
                  + (f" hard {lh.item():.4f}" if hard else ""), flush=True)
        if time.time() - t_ck > 180:
            state["train_sec"] += time.time() - t0; t0 = time.time()
            ckpt()
    state["train_sec"] += time.time() - t0


print("start", vars(a), flush=True)
if state["phase"] == "init":
    bad = certify(dec)
    rec = {"round": 0, "cert_fail_w1": sum(len(x) == 1 for x in bad), "cert_fail_w2": sum(len(x) == 2 for x in bad),
           "cert_sec": state["enum_sec"]}
    log["hard"] = bad if a.arm == "certified" else []
    rec["hard_size"] = len(log["hard"])
    log["rounds"].append(rec)
    print("ROUND 0", rec, flush=True)
    state["phase"] = "train"
    ckpt()

while state["phase"] != "final":
    last = log["rounds"][-1]
    stop_c = a.arm == "certified" and last["round"] > 0 and last["cert_fail_w1"] + last["cert_fail_w2"] == 0
    if stop_c or state["round"] >= a.max_rounds:
        log["stop_reason"] = "certificate passed" if stop_c else "max rounds"
        state["phase"] = "final"; ckpt(); break
    if state["phase"] == "train":
        train_round()
        state["phase"] = "cert"; ckpt()
    if state["phase"] == "cert":
        bad = certify(dec)
        r = state["round"] + 1
        rec = {"round": r, "cert_fail_w1": sum(len(x) == 1 for x in bad), "cert_fail_w2": sum(len(x) == 2 for x in bad),
               "cert_sets": bad[:200]}
        if a.arm == "certified":
            hs = {tuple(x) for x in log["hard"]}
            rec["new_failing"] = sum(tuple(x) not in hs for x in bad)
            log["hard"] += [x for x in bad if tuple(x) not in hs]
        rec["hard_size"] = len(log["hard"])
        rec["wall_sec"] = time.time() - t_wall0
        log["rounds"].append(rec)
        print("ROUND", {k: v for k, v in rec.items() if k != "cert_sets"}, flush=True)
        torch.save(net.state_dict(), DIR / f"model_round{r}.pt")
        state["round"] = r; state["step"] = 0; state["phase"] = "train"
        ckpt()

if "ler" not in log:
    net.eval()
    ref = fp32_decoder()
    ler = {}
    with torch.no_grad():
        for p, n in EVAL:
            smp = nvidia_circuit(D, p).compile_detector_sampler(seed=777)
            A, B = [], []
            for c in range(0, n, 200_000):
                det, obs = smp.sample(min(200_000, n - c), separate_observables=True)
                det = det.astype(np.uint8)
                A.append(ref.decode_numpy(det)[:, 0] != obs[:, 0]); B.append(dec.decode_numpy(det)[:, 0] != obs[:, 0])
            A, B = np.concatenate(A), np.concatenate(B)
            ler[str(p)] = {"shots": n, "orig_fail": int(A.sum()), "ft_fail": int(B.sum()),
                           "orig_only": int((A & ~B).sum()), "ft_only": int((~A & B).sum())}
            print("LER", p, ler[str(p)], flush=True)
    log["ler"] = ler
    log["rounds_trained"] = state["round"]
    torch.save(net.state_dict(), DIR / "model_final.pt")
    ckpt()
if "fp16_cert" not in log:
    d16 = NvidiaDecoder(D, P_MATCH, model=a.model, device="cuda", batch=4096)   # fp16 autocast pipeline
    d16.pipe.model.load_state_dict({k: v.half() for k, v in net.state_dict().items()})
    bad = certify(d16)
    log["fp16_cert"] = {"cert_fail_w1": sum(len(x) == 1 for x in bad), "cert_fail_w2": sum(len(x) == 2 for x in bad),
                        "sets": bad[:200]}
    print("FP16 CERT", {k: v for k, v in log["fp16_cert"].items() if k != "sets"}, flush=True)
    log["wall_sec_total"] = time.time() - t_wall0
    log["train_sec"], log["enum_sec"] = state["train_sec"], state["enum_sec"]
    log["done"] = True
    ckpt()
print("DONE", flush=True)
