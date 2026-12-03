"""GNN decoder over the detector graph (Lange et al. style, fixed graph for fast batching).

Nodes: all detectors. Node features: fired bit + (x, y, t) coordinates.
Edges: two detectors are connected if some fault mechanism flips both.
Graph convolutions with edge weights, then mean+max pooling over fired nodes, then MLP -> logical logits.
"""
import numpy as np
import stim
import torch
import torch.nn as nn

from .dem import FaultModel


def detector_graph(circuit: stim.Circuit, fm: FaultModel):
    coords = circuit.get_detector_coordinates()
    n = fm.H.shape[0]
    xyz = np.array([coords[i][:3] for i in range(n)], dtype=np.float32)
    xyz = (xyz - xyz.mean(0)) / (xyz.std(0) + 1e-6)
    A = np.zeros((n, n), np.float32)
    for j in range(fm.num_faults):
        dets = np.flatnonzero(fm.H[:, j])
        for a in dets:
            for b in dets:
                if a != b:
                    A[a, b] = 1.0
    A += np.eye(n, dtype=np.float32)
    deg = A.sum(1, keepdims=True)
    return torch.tensor(xyz), torch.tensor(A / deg)  # row-normalised adjacency


class GNNDecoder(nn.Module):
    def __init__(self, xyz: torch.Tensor, A: torch.Tensor, n_obs: int, hidden: int = 64, layers: int = 4):
        super().__init__()
        self.register_buffer("xyz", xyz)
        self.register_buffer("A", A)
        self.inp = nn.Linear(4, hidden)
        self.convs = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_obs))

    def forward(self, s: torch.Tensor) -> torch.Tensor:  # s: (B, n) float
        B = s.shape[0]
        x = torch.cat([s.unsqueeze(-1), self.xyz.expand(B, -1, -1)], -1)
        h = torch.relu(self.inp(x))
        for conv in self.convs:
            m = torch.einsum("ij,bjh->bih", self.A, h)
            h = h + torch.relu(conv(torch.cat([h, m], -1)))
        mask = s.unsqueeze(-1)
        cnt = mask.sum(1).clamp(min=1)
        mean = (h * mask).sum(1) / cnt
        mx = (h * mask - 1e4 * (1 - mask)).max(1).values * (cnt > 0).float()
        return self.head(torch.cat([mean, mx], -1))

    @torch.no_grad()
    def decode_numpy(self, s: np.ndarray, batch: int = 8192) -> np.ndarray:
        dev = self.A.device
        out = []
        for i in range(0, len(s), batch):
            x = torch.tensor(s[i:i + batch], dtype=torch.float32, device=dev)
            out.append((self(x) > 0).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.head[-1].out_features), bool)

    @torch.no_grad()
    def logits_numpy(self, s: np.ndarray, batch: int = 8192) -> np.ndarray:
        dev = self.A.device
        out = [self(torch.tensor(s[i:i + batch], dtype=torch.float32, device=dev)).cpu().numpy()
               for i in range(0, len(s), batch)]
        return np.concatenate(out)
