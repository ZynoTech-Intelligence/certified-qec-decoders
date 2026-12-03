"""Train the GNN decoder on Stim samples, compare LER with MWPM, save the model.

Usage: python experiments/02_train_gnn.py --d 3 --steps 3000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.gnn import GNNDecoder, detector_graph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=3)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--p_train", type=float, nargs="+", default=[0.002, 0.004, 0.006])
ap.add_argument("--p_test", type=float, default=0.004)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

c_ref = surface_code_circuit(a.d, a.p_test)
fm = fault_model(c_ref)
xyz, A = detector_graph(c_ref, fm)
model = GNNDecoder(xyz, A, fm.L.shape[0]).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
samplers = [surface_code_circuit(a.d, p).compile_detector_sampler(seed=a.seed + i) for i, p in enumerate(a.p_train)]

t0 = time.time()
for step in range(1, a.steps + 1):
    det, obs = samplers[step % len(samplers)].sample(a.batch, separate_observables=True)
    x = torch.tensor(det, dtype=torch.float32, device=dev)
    y = torch.tensor(obs, dtype=torch.float32, device=dev)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 500 == 0:
        print(f"step {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

# Evaluate vs MWPM on fresh samples
model.eval()
det, obs = c_ref.compile_detector_sampler(seed=999).sample(200_000, separate_observables=True)
gnn_ler = np.mean(np.any(model.decode_numpy(det) != obs, 1))
m = pymatching.Matching.from_detector_error_model(c_ref.detector_error_model(decompose_errors=True))
mw_ler = np.mean(np.any(m.decode_batch(det).astype(bool) != obs, 1))
print(f"d={a.d} p={a.p_test}: GNN LER {gnn_ler:.5f} | MWPM LER {mw_ler:.5f}")

out = ROOT / "results" / f"gnn_d{a.d}_s{a.seed}.pt"
out.parent.mkdir(exist_ok=True)
torch.save(model.state_dict(), out)
print("saved", out)
