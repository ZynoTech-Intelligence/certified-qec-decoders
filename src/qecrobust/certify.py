"""Exhaustive effective-distance certification.

A decoder fails on fault set e iff decode(H e) != L e. We enumerate every fault
set of weight w = 1..w_max and count failures. If no fault set of weight <= w
fails, that is a proof (for this exact model) that d_eff > w.
"""
from dataclasses import dataclass, field
from itertools import combinations
from math import comb
from typing import Callable

import numpy as np

from .dem import FaultModel

# A decoder maps a batch of syndromes (B, n_det) bool -> logical predictions (B, n_obs) bool.
Decoder = Callable[[np.ndarray], np.ndarray]


@dataclass
class CertResult:
    total: dict = field(default_factory=dict)      # weight -> number of fault sets checked
    failures: dict = field(default_factory=dict)   # weight -> number that fail
    examples: dict = field(default_factory=dict)   # weight -> up to 10 failing fault sets

    @property
    def min_failing_weight(self):
        fails = [w for w, f in sorted(self.failures.items()) if f > 0]
        return fails[0] if fails else None

    def summary(self) -> str:
        rows = [f"w={w}: {self.failures[w]}/{self.total[w]} fail" for w in sorted(self.total)]
        m = self.min_failing_weight
        verdict = f"d_eff = {m}" if m else f"d_eff > {max(self.total)} (no failures found)"
        return "; ".join(rows) + f"  =>  {verdict}"


def _batches(N: int, w: int, batch: int):
    buf = []
    for c in combinations(range(N), w):
        buf.append(c)
        if len(buf) == batch:
            yield np.array(buf)
            buf = []
    if buf:
        yield np.array(buf)


def certify(fm: FaultModel, decode: Decoder, w_max: int, batch: int = 200_000,
            limit_per_weight: int | None = None) -> CertResult:
    """Check every fault set of weight 1..w_max (or stop at limit_per_weight, which voids the proof)."""
    Ht = fm.H.T.astype(np.uint8)  # (N, n_det)
    Lt = fm.L.T.astype(np.uint8)  # (N, n_obs)
    res = CertResult()
    for w in range(1, w_max + 1):
        checked = fails = 0
        ex = []
        for idx in _batches(fm.num_faults, w, batch):
            s = np.bitwise_xor.reduce(Ht[idx], axis=1).astype(bool)   # (B, n_det)
            y = np.bitwise_xor.reduce(Lt[idx], axis=1).astype(bool)   # (B, n_obs)
            bad = np.any(decode(s) != y, axis=1)
            fails += int(bad.sum())
            checked += len(idx)
            if len(ex) < 10:
                ex += [tuple(r) for r in idx[bad][: 10 - len(ex)]]
            if limit_per_weight and checked >= limit_per_weight:
                break
        res.total[w], res.failures[w], res.examples[w] = checked, fails, ex
    return res


def num_patterns(N: int, w_max: int) -> int:
    return sum(comb(N, w) for w in range(1, w_max + 1))
