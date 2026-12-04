"""Wrapper around the published GNN decoder of Lange et al. (PRR 7, 023181, 2025).

Source: https://github.com/LangeMoritz/GNN_decoder  (MIT licence), commit
15d8443bedf7862ef72ec1b5239ecd01163eb8d6. The model class GNN_7 and the syndrome-to-graph
code below are copied from src/gnn_models.py and src/decoder.py of that repository, with
only these changes:
  * knn_graph from torch-cluster is replaced by an exact brute-force k-NN (no wheel exists
    for our torch version). Same definition: k nearest other nodes in the same graph,
    edges point neighbour -> centre. Tie order may differ; we check accuracy against MWPM
    and the paper.
  * Empty syndromes are predicted as "no flip" (the original never feeds them to the net
    and counts them as correct, which is the same thing).
Weights: models/circuit_level_noise/d{d}/d{d}_d_t_{d}.pt from the same commit.
"""
import numpy as np
import stim
import torch
from torch import nn
from torch_geometric.nn import GraphConv, global_mean_pool


class GNN_7(torch.nn.Module):  # verbatim from Lange et al., gnn_models.py
    def __init__(self, hidden_channels_GCN=[32, 128, 256, 512, 512, 256, 256],
                 hidden_channels_MLP=[256, 128, 64], num_node_features=5, num_classes=1,
                 manual_seed=12345):
        super().__init__()
        if manual_seed is not None:
            torch.manual_seed(manual_seed)
        channels = [num_node_features] + hidden_channels_GCN
        self.graph_layers = nn.ModuleList(
            [GraphConv(i, o) for (i, o) in zip(channels[:-1], channels[1:])])
        channels = hidden_channels_GCN[-1:] + hidden_channels_MLP
        self.dense_layers = nn.ModuleList(
            [nn.Linear(i, o) for (i, o) in zip(channels[:-1], channels[1:])])
        self.output_layer = nn.Linear(hidden_channels_MLP[-1], num_classes)

    def forward(self, x, edge_index, batch, edge_attr):
        for layer in self.graph_layers:
            x = layer(x, edge_index, edge_attr)
            x = torch.nn.functional.relu(x, inplace=True)
        x = global_mean_pool(x, batch)
        for layer in self.dense_layers:
            x = layer(x)
            x = torch.nn.functional.relu(x, inplace=True)
        return self.output_layer(x)


def knn_graph(pos, k, batch):
    """Exact k-NN within each graph (excluding self). Returns edge_index [2, E], row 0 = neighbour."""
    src, dst = [], []
    order = torch.argsort(batch, stable=True)
    pos, batch = pos[order], batch[order]
    counts = torch.bincount(batch)
    start = 0
    for n in counts.tolist():
        if n > 1:
            P = pos[start:start + n]
            D = torch.cdist(P, P)
            D.fill_diagonal_(float("inf"))
            kk = min(k, n - 1)
            nb = torch.topk(D, kk, largest=False).indices  # (n, kk)
            centre = torch.arange(n, device=pos.device).unsqueeze(1).expand(-1, kk)
            src.append(order[start + nb.reshape(-1)])
            dst.append(order[start + centre.reshape(-1)])
        start += n
    if not src:
        return torch.zeros(2, 0, dtype=torch.long, device=pos.device)
    return torch.stack([torch.cat(src), torch.cat(dst)])


class LangeDecoder:
    def __init__(self, weights_path: str, d: int, d_t: int, device="cpu"):
        ck = torch.load(weights_path, map_location=device, weights_only=False)
        ms, gs = ck["model_settings"], ck["graph_settings"]
        self.k, self.power, self.device, self.d, self.d_t = gs["m_nearest_nodes"], gs["power"], device, d, d_t
        self.model = GNN_7(ms["hidden_channels_GCN"], ms["hidden_channels_MLP"],
                           gs["n_node_features"], gs["n_classes"]).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        circuit = stim.Circuit.generated("surface_code:rotated_memory_z", rounds=d_t, distance=d)
        dc = np.array(list(circuit.get_detector_coordinates().values()))
        dc[:, :2] = dc[:, :2] / 2
        self.detector_coordinates = dc.astype(np.uint8)
        sz = d + 1
        sx = np.zeros((sz, sz), dtype=np.uint8)
        sx[::2, 1:sz - 1:2] = 1
        sx[1::2, 2::2] = 1
        sz_ = np.rot90(sx) * 3
        self.syndrome_mask = np.dstack([sx + sz_] * (d_t + 1))

    def _syndrome_3D(self, det):  # verbatim logic of stim_to_syndrome_3D
        mask = np.repeat(self.syndrome_mask[None, ...], det.shape[0], 0)
        s3 = np.zeros_like(mask)
        c = self.detector_coordinates
        s3[:, c[:, 1], c[:, 0], c[:, 2]] = det
        s3[np.nonzero(s3)] = mask[np.nonzero(s3)]
        return s3

    def _graphs(self, det):  # verbatim logic of get_batch_of_graphs
        s = self._syndrome_3D(det).astype(np.float32)
        inds = np.nonzero(s)
        defects = s[inds]
        inds = np.transpose(np.array(inds))
        xd, zd = defects == 1, defects == 3
        nf = np.zeros((defects.shape[0], 6), dtype=np.float32)
        nf[xd, 0] = 1
        nf[xd, 2:] = inds[xd, ...]
        nf[zd, 1] = 1
        nf[zd, 2:] = inds[zd, ...]
        x = torch.tensor(nf[:, [0, 1, 3, 4, 5]]).to(self.device)
        b = torch.tensor(nf[:, 2]).long().to(self.device)
        pos = x[:, 2:]
        ei = knn_graph(pos, self.k, b)
        dist = torch.sqrt(((pos[ei[0]] - pos[ei[1]]) ** 2).sum(1, keepdim=True))
        return x, ei, b, 1 / dist ** self.power

    @torch.no_grad()
    def logits_numpy(self, det: np.ndarray, batch: int = 1024) -> np.ndarray:
        det = np.asarray(det, dtype=bool)
        out = np.full((len(det), 1), -1e3, np.float32)  # empty syndrome -> "no flip"
        nz = np.flatnonzero(det.any(1))
        for i in range(0, len(nz), batch):
            idx = nz[i:i + batch]
            x, ei, b, ea = self._graphs(det[idx].astype(np.uint8))
            # b holds positions 0..len(idx)-1 in the sub-batch; global_mean_pool needs contiguous ids
            out[idx] = self.model(x, ei, b, ea).cpu().numpy()
        return out

    def decode_numpy(self, det: np.ndarray) -> np.ndarray:
        return self.logits_numpy(det) > 0


def knn_graph_batched(pos, k, batch):
    """Same graph as knn_graph, computed for all graphs at once on a padded (B, M, M) distance tensor.
    Used only for throughput; experiments/31_* check that predictions agree with knn_graph."""
    order = torch.argsort(batch, stable=True)
    pos, batch = pos[order], batch[order]
    counts = torch.bincount(batch)
    B, M = len(counts), int(counts.max())
    start = torch.cumsum(counts, 0) - counts
    local = torch.arange(len(batch), device=pos.device) - start[batch]
    P = torch.full((B, M, pos.shape[1]), 0.0, device=pos.device, dtype=pos.dtype)
    P[batch, local] = pos
    D = torch.cdist(P, P)
    valid = torch.zeros(B, M, dtype=torch.bool, device=pos.device)
    valid[batch, local] = True
    D.masked_fill_(~valid[:, None, :], float("inf"))
    D.masked_fill_(torch.eye(M, dtype=torch.bool, device=pos.device)[None], float("inf"))
    kk = min(k, M - 1)
    if kk <= 0:
        return torch.zeros(2, 0, dtype=torch.long, device=pos.device)
    val, nb = torch.topk(D, kk, dim=2, largest=False)        # (B, M, kk)
    keep = torch.isfinite(val) & valid[:, :, None]
    g = start[:, None, None].expand_as(nb)
    src = (g + nb)[keep]
    dst = (g + torch.arange(M, device=pos.device)[None, :, None].expand_as(nb))[keep]
    return torch.stack([order[src], order[dst]])


class FastLangeDecoder(LangeDecoder):
    """LangeDecoder with the batched k-NN graph (same model and features)."""

    def _graphs(self, det):
        s = self._syndrome_3D(det).astype(np.float32)
        inds = np.nonzero(s)
        defects = s[inds]
        inds = np.transpose(np.array(inds))
        xd, zd = defects == 1, defects == 3
        nf = np.zeros((defects.shape[0], 6), dtype=np.float32)
        nf[xd, 0] = 1
        nf[xd, 2:] = inds[xd, ...]
        nf[zd, 1] = 1
        nf[zd, 2:] = inds[zd, ...]
        x = torch.tensor(nf[:, [0, 1, 3, 4, 5]]).to(self.device)
        b = torch.tensor(nf[:, 2]).long().to(self.device)
        pos = x[:, 2:]
        ei = knn_graph_batched(pos, self.k, b)
        dist = torch.sqrt(((pos[ei[0]] - pos[ei[1]]) ** 2).sum(1, keepdim=True))
        return x, ei, b, 1 / dist ** self.power
