"""Compare attacks against exhaustive ground truth at weight w.

Reports, per attack and budget: failures found / all true failures, and whether the
attack found at least one failure (the question a practitioner asks).
Usage: python experiments/04_attack_vs_truth.py --d 5 --w 2 --seed 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.attack import annealing_attack, random_attack  # noqa: E402
from qecrobust.certify import certify  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.gnn import GNNDecoder, detector_graph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--w", type=int, default=2)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--budgets", type=int, nargs="+", default=[10_000, 50_000, 200_000])
ap.add_argument("--trials", type=int, default=5)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
c = surface_code_circuit(a.d, 0.004)
fm = fault_model(c)
xyz, A = detector_graph(c, fm)
m = GNNDecoder(xyz, A, fm.L.shape[0]).to(dev)
m.load_state_dict(torch.load(ROOT / "results" / f"gnn_d{a.d}_s{a.seed}.pt", map_location=dev))
m.eval()

truth = certify(fm, m.decode_numpy, a.w)
n_true = truth.failures[a.w]
print(f"d={a.d} w={a.w}: exhaustive {n_true}/{truth.total[a.w]} fail  ({truth.summary()})")
for B in a.budgets:
    for name, fn in [("random", lambda r: random_attack(fm, m.decode_numpy, a.w, B, r)),
                     ("anneal", lambda r: annealing_attack(fm, m.logits_numpy, a.w, B, r))]:
        got = [len(fn(np.random.default_rng(k))[0]) for k in range(a.trials)]
        hit = sum(g > 0 for g in got)
        print(f"  budget {B:>7}: {name:6s} found {np.mean(got):8.1f} distinct failures "
              f"(recall {np.mean(got)/max(n_true,1):.3f}); hit>=1 in {hit}/{a.trials} trials")
