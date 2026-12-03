"""Black-box attacks that search for low-weight fault sets the decoder gets wrong.

All attacks work on physical fault mechanisms (columns of H), so every found failure
is a real fault set with a known true logical effect. Each attack returns the list of
failing fault sets it found and how many decoder calls it used.
"""
import numpy as np

from .dem import FaultModel


def _fails(fm: FaultModel, decode, sets: np.ndarray) -> np.ndarray:
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    s = np.bitwise_xor.reduce(Ht[sets], axis=1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[sets], axis=1).astype(bool)
    return np.any(decode(s) != y, axis=1)


def random_attack(fm, decode, w, budget, rng, batch=4096):
    found, calls = set(), 0
    while calls < budget:
        n = min(batch, budget - calls)
        sets = np.sort(np.stack([rng.choice(fm.num_faults, w, replace=False) for _ in range(n)]), 1)
        bad = _fails(fm, decode, sets)
        found |= {tuple(r) for r in sets[bad]}
        calls += n
    return found, calls


def _margin(fm, decode_logits, sets):
    """Signed margin: >0 means decoder is correct. Lower means closer to failure."""
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    s = np.bitwise_xor.reduce(Ht[sets], axis=1).astype(bool)
    y = np.bitwise_xor.reduce(Lt[sets], axis=1).astype(bool)
    z = decode_logits(s)
    return np.min(np.where(y, z, -z), axis=1)


def annealing_attack(fm, decode_logits, w, budget, rng, chains=512, T0=2.0):
    """Parallel simulated annealing. Move = swap one fault in the set for a random other.
    Uses the network's logit margin as the energy (grey-box: logits only, no gradients)."""
    N = fm.num_faults
    cur = np.sort(np.stack([rng.choice(N, w, replace=False) for _ in range(chains)]), 1)
    e = _margin(fm, decode_logits, cur)
    found, calls, steps = set(), chains, max(1, budget // chains - 1)
    for k in range(steps):
        T = T0 * (1 - k / steps) + 1e-3
        prop = cur.copy()
        pos = rng.integers(0, w, chains)
        prop[np.arange(chains), pos] = rng.integers(0, N, chains)
        ok = np.array([len(set(r)) == w for r in prop])
        prop[~ok] = cur[~ok]
        prop.sort(1)
        e2 = _margin(fm, decode_logits, prop)
        calls += chains
        acc = (e2 < e) | (rng.random(chains) < np.exp(-np.clip((e2 - e) / T, 0, 50)))
        cur[acc], e[acc] = prop[acc], e2[acc]
        found |= {tuple(r) for r in cur[e < 0]}
    return found, calls
