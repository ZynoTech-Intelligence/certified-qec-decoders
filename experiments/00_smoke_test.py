"""Smoke test: surface-code memory experiment in Stim, decoded with PyMatching."""
import stim, pymatching, numpy as np

for d in (3, 5):
    for p in (0.001, 0.005):
        c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                                   after_clifford_depolarization=p, before_measure_flip_probability=p,
                                   after_reset_flip_probability=p)
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        det, obs = c.compile_detector_sampler().sample(20000, separate_observables=True)
        ler = np.mean(m.decode_batch(det)[:, 0] != obs[:, 0])
        print(f"d={d} p={p}: logical error rate {ler:.4f}")
