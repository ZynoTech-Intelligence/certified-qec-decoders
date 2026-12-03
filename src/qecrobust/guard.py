"""Exact low-weight guard.

Lemma: two fault sets of weight <= t with the same syndrome have the same logical
effect. So a table {syndrome of weight<=t faults -> logical} is well defined, and a
decoder that answers from the table when it can (else asks the network) has d_eff >= t+1
for ANY network.
"""
from itertools import combinations

import numpy as np

from .dem import FaultModel


def build_table(fm: FaultModel, t: int) -> dict:
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    table = {np.zeros(fm.H.shape[0], bool).tobytes(): np.zeros(fm.L.shape[0], bool)}
    for w in range(1, t + 1):
        for idx in combinations(range(fm.num_faults), w):
            idx = list(idx)
            s = np.bitwise_xor.reduce(Ht[idx], 0).astype(bool).tobytes()
            l = np.bitwise_xor.reduce(Lt[idx], 0).astype(bool)
            if s in table and not np.array_equal(table[s], l):
                raise AssertionError("lemma violated: t exceeds (d-1)//2 for this model")
            table.setdefault(s, l)
    return table


def guarded(table: dict, net):
    def dec(s: np.ndarray) -> np.ndarray:
        out = net(s).copy()
        for i, row in enumerate(s):
            hit = table.get(row.tobytes())
            if hit is not None:
                out[i] = hit
        return out
    return dec
