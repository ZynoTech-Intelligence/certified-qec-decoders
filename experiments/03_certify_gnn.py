"""Exhaustively certify a trained GNN's effective distance (and G2-guarded version).

Usage: python experiments/03_certify_gnn.py --d 3 --w_max 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.certify import certify  # noqa: E402
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.guard import build_table, guarded  # noqa: E402
from qecrobust.gnn import GNNDecoder, detector_graph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=3)
ap.add_argument("--w_max", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

c = surface_code_circuit(a.d, 0.004)
fm = fault_model(c)
xyz, A = detector_graph(c, fm)
model = GNNDecoder(xyz, A, fm.L.shape[0])
model.load_state_dict(torch.load(ROOT / "results" / f"gnn_d{a.d}_s{a.seed}.pt", map_location="cpu"))
model.eval()
dem = c.detector_error_model(decompose_errors=True)
matcher = pymatching.Matching.from_detector_error_model(dem)
t = (a.d - 1) // 2


def gnn(s):
    return model.decode_numpy(s)


g2 = guarded(build_table(fm, t), gnn)


print(f"d={a.d} N={fm.num_faults} t={t}")
print("GNN :", certify(fm, gnn, a.w_max).summary())
print("G2  :", certify(fm, g2, a.w_max).summary())
