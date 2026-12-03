"""Circuits and fault mechanisms from Stim detector error models."""
from dataclasses import dataclass

import numpy as np
import stim


def surface_code_circuit(d: int, p: float, rounds: int | None = None) -> stim.Circuit:
    """Rotated surface code memory-Z with uniform circuit-level depolarizing noise."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds or d,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        before_round_data_depolarization=p,
    )


@dataclass
class FaultModel:
    """Fault mechanisms as columns: H (detectors x N), L (observables x N), priors p (N)."""
    H: np.ndarray  # bool, shape (n_det, N)
    L: np.ndarray  # bool, shape (n_obs, N)
    p: np.ndarray  # float, shape (N,)

    @property
    def num_faults(self) -> int:
        return self.H.shape[1]

    def syndrome(self, faults) -> np.ndarray:
        return np.bitwise_xor.reduce(self.H[:, list(faults)], axis=1) if len(faults) else np.zeros(self.H.shape[0], bool)

    def logical(self, faults) -> np.ndarray:
        return np.bitwise_xor.reduce(self.L[:, list(faults)], axis=1) if len(faults) else np.zeros(self.L.shape[0], bool)


def fault_model(circuit: stim.Circuit) -> FaultModel:
    """Each DEM `error` instruction is one fault mechanism (suggested decompositions merged)."""
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    n_det, n_obs = dem.num_detectors, dem.num_observables
    cols_h, cols_l, probs = [], [], []
    for inst in dem:
        if inst.type != "error":
            continue
        h = np.zeros(n_det, bool)
        l = np.zeros(n_obs, bool)
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                h[t.val] ^= True
            elif t.is_logical_observable_id():
                l[t.val] ^= True
        cols_h.append(h)
        cols_l.append(l)
        probs.append(inst.args_copy()[0])
    return FaultModel(np.stack(cols_h, 1), np.stack(cols_l, 1), np.array(probs))
