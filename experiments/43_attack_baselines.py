"""Published-style attack baselines on Lange's d=5 GNN (phase 3; complements 33_attack_eval.py).

The network's input is a graph built from the SET of non-trivial detectors, so there is no input gradient
with respect to the fault indicators x in {0,1}^N. We therefore relax x into a distribution and optimise it:
  * relax  : continuous relaxation of the fault indicators. Logits theta in R^N define a distribution over
             fault pairs (Gumbel-top-2, i.e. sampling without replacement from softmax(theta)). We minimise
             the expected margin E[m(e)] with the score-function (REINFORCE) gradient, batch mean baseline,
             Adam (lr 0.5) and an entropy bonus. This is also a one-step policy-gradient agent, in the spirit
             of the reinforcement-learning attack of Ikeda et al. (agent picks faults, reward = -margin).
  * rlseq  : sequential policy-gradient agent (closer to Ikeda et al.): the agent picks the first fault from
             softmax(theta1) and the second from softmax(theta2 + U[f1] V^T) (rank-16 interaction), reward
             = -margin of the resulting pair; REINFORCE with baseline.
  * cem    : cross-entropy method on independent per-fault probabilities (elite 10%, smoothing 0.3).
For all methods a pair that was already found gets reward equal to the batch mean (tabu), so the search
keeps looking for new pairs. Recall is measured against the complete list of 27 failing pairs (exhaustive
certificate). 10 seeds, budgets 2e4, 1e5, 4e5 decoder calls (independent runs per budget, batch 512).
Checkpoint after every run: results/attack_baselines.json (atomic).
"""
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import _fails, _margin  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import FastLangeDecoder  # noqa: E402

OUT = ROOT / "results/attack_baselines.json"
B = 512
BUDGETS = [20_000, 100_000, 400_000]
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = FastLangeDecoder(ROOT / "external/lange_models/d5_d_t_5.pt", 5, 5, dev)
fm = fault_model(surface_code_circuit(5, 1e-3))
N = fm.num_faults
res = json.load(open(OUT)) if OUT.exists() else {}
if "truth" not in res:
    P = np.array(list(combinations(range(N), 2)))
    bad = []
    with torch.no_grad():
        for i in range(0, len(P), 200_000):
            idx = P[i:i + 200_000]
            bad += [list(map(int, r)) for r in idx[_fails(fm, net.decode_numpy, idx)]]
    res["truth"] = bad
TRUTH = {tuple(x) for x in res["truth"]}
print("truth", len(TRUTH), flush=True)


def margin(S):
    with torch.no_grad():
        return _margin(fm, lambda s: net.logits_numpy(s, batch=4096), np.sort(S, 1))


def shaped(m, S, found):
    r = -np.clip(m, -20, 20)
    seen = np.array([tuple(sorted(x)) in found for x in S.tolist()])
    if seen.any() and (~seen).any():
        r[seen] = r[~seen].mean()
    return r


def run_relax(budget, rng):
    torch.manual_seed(int(rng.integers(1 << 31)))
    th = torch.zeros(N, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.5)
    found, calls = set(), 0
    while calls + B <= budget:
        g = th.detach() - torch.log(-torch.log(torch.rand(B, N)))
        S = torch.topk(g, 2, 1).indices
        m = margin(S.numpy()); calls += B
        found |= {tuple(sorted(x)) for x in S.numpy()[m < 0].tolist()}
        r = torch.tensor(shaped(m, S.numpy(), found), dtype=torch.float32)
        lsm = torch.log_softmax(th, 0)
        a, b = S[:, 0], S[:, 1]
        lp = lsm[a] + lsm[b] - torch.log1p(-lsm[a].exp().clamp(max=1 - 1e-6))
        ent = -(lsm.exp() * lsm).sum()
        loss = -((r - r.mean()) * lp).mean() - 0.01 * ent
        opt.zero_grad(); loss.backward(); opt.step()
    return found, calls


def run_rlseq(budget, rng, k=16):
    torch.manual_seed(int(rng.integers(1 << 31)))
    t1 = torch.zeros(N, requires_grad=True); t2 = torch.zeros(N, requires_grad=True)
    U = (0.01 * torch.randn(N, k)).requires_grad_(); V = (0.01 * torch.randn(N, k)).requires_grad_()
    opt = torch.optim.Adam([t1, t2, U, V], lr=0.3)
    found, calls = set(), 0
    while calls + B <= budget:
        l1 = torch.log_softmax(t1, 0)
        a = torch.multinomial(l1.exp().detach(), B, replacement=True)
        z2 = t2[None] + U[a] @ V.T
        z2 = z2.masked_fill(torch.nn.functional.one_hot(a, N).bool(), -1e9)
        l2 = torch.log_softmax(z2, 1)
        b = torch.multinomial(l2.exp().detach(), 1)[:, 0]
        S = torch.stack([a, b], 1).numpy()
        m = margin(S); calls += B
        found |= {tuple(sorted(x)) for x in S[m < 0].tolist()}
        r = torch.tensor(shaped(m, S, found), dtype=torch.float32)
        lp = l1[a] + l2[torch.arange(B), b]
        ent = -(l1.exp() * l1).sum()
        loss = -((r - r.mean()) * lp).mean() - 0.01 * ent
        opt.zero_grad(); loss.backward(); opt.step()
    return found, calls


def run_cem(budget, rng, elite=0.1, alpha=0.3):
    q = np.full(N, 1.0 / N)
    found, calls = set(), 0
    while calls + B <= budget:
        S = np.stack([rng.choice(N, 2, replace=False, p=q) for _ in range(B)])
        m = margin(S); calls += B
        found |= {tuple(sorted(x)) for x in S[m < 0].tolist()}
        r = shaped(m, S, found)
        E = S[np.argsort(-r)[:int(elite * B)]]
        f = np.bincount(E.ravel(), minlength=N) / E.size
        q = (1 - alpha) * q + alpha * f
        q = 0.98 * q + 0.02 / N
        q /= q.sum()
    return found, calls


METHODS = {"relax": run_relax, "rlseq": run_rlseq, "cem": run_cem}
for name, fn in METHODS.items():
    for bud in BUDGETS:
        for seed in range(10):
            key = f"{name}|{bud}|{seed}"
            if key in res:
                continue
            found, calls = fn(bud, np.random.default_rng([seed, bud, 43]))
            true = sorted(x for x in found if x in TRUTH)
            res[key] = {"recall": len(true), "found": len(found), "calls": calls}
            print(key, res[key], flush=True)
            tmp = str(OUT) + ".tmp"
            json.dump(res, open(tmp, "w")); os.replace(tmp, OUT)
res["complete"] = True
json.dump(res, open(OUT, "w"))
print("DONE", flush=True)
