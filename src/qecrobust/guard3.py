"""Exact guard for t = 3 without the full weight-3 table (meet in the middle).

Table T holds every syndrome made by <= 2 faults -> its logical effect.
Query for syndrome s:
  1. if s in T: answer T[s].
  2. else let D be the first fired detector. For each fault a that flips D:
       if s xor h_a in T: answer T[s xor h_a] xor l_a.
  3. else: ask the network.

Why it is exact for every fault set e with |e| <= 3:
  * |e| <= 2: s is in T (step 1).
  * |e| = 3: D fires, so an odd number of faults in e flip D; take one, a. Then
    e minus {a} has weight 2 and syndrome s xor h_a, which is in T (step 2).
  * Whatever explanation e' (weight <= 3) the guard finds, e xor e' has weight <= 6 < d = 7
    and zero syndrome, so it is not a logical operator: e' and e have the same logical
    effect (the lemma). Hence the answer is correct and d_eff >= 4 for ANY network.
Cost: |T| = 1 + N + N(N-1)/2 (18.1M at d=7), at most deg(D) extra lookups per syndrome.
"""
import numpy as np

from .dem import FaultModel


class Guard3:
    def __init__(self, fm: FaultModel, verbose=True):
        Hp = np.packbits(fm.H.T.astype(np.uint8), axis=1)      # (N, bytes)
        Lb = fm.L.T.astype(np.uint8) @ (1 << np.arange(fm.L.shape[0]))  # logical as int
        N = fm.num_faults
        self.Hp, self.Lb, self.n_obs = Hp, Lb.astype(np.int64), fm.L.shape[0]
        self.faults_on = [np.flatnonzero(fm.H[i]) for i in range(fm.H.shape[0])]
        T = {bytes(Hp.shape[1]): 0}
        for i in range(N):
            T[Hp[i].tobytes()] = int(self.Lb[i])
        for i in range(N - 1):
            S = Hp[i] ^ Hp[i + 1:]
            L = self.Lb[i] ^ self.Lb[i + 1:]
            for row, l in zip(S, L.tolist()):
                T[row.tobytes()] = l      # lemma: duplicates agree, so overwrite is safe
            if verbose and i % 1000 == 0:
                print(f"  guard table: {i}/{N} rows, {len(T):,} syndromes", flush=True)
        self.T = T

    def lookup(self, s_row: np.ndarray):
        """s_row: bool (n_det,). Returns logical int, or None if no <=3-fault explanation."""
        key = np.packbits(s_row.astype(np.uint8))
        hit = self.T.get(key.tobytes())
        if hit is not None:
            return hit
        fired = np.flatnonzero(s_row)
        if len(fired) == 0:
            return 0
        for a in self.faults_on[fired[0]]:
            hit = self.T.get((key ^ self.Hp[a]).tobytes())
            if hit is not None:
                return hit ^ int(self.Lb[a])
        return None

    def wrap(self, net):
        def dec(s: np.ndarray) -> np.ndarray:
            out = net(s).copy()
            bits = 1 << np.arange(self.n_obs)
            for i, row in enumerate(s):
                l = self.lookup(row)
                if l is not None:
                    out[i] = (l & bits) > 0
            return out
        return dec
