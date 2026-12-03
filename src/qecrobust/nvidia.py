"""Wrapper around NVIDIA's Ising pre-decoder for the surface code (pre-decoder + PyMatching).

Source: https://github.com/NVIDIA/ising-decoding (Apache-2.0), commit
8eaf5797cf578e770af631ca422f79dc2d71a6ca, cloned in code/external/ising-decoding.
Weights: Hugging Face nvidia/Ising-Decoder-SurfaceCode-1-Fast (R=9, v1.0.77, fp16) and
-1-Accurate (R=13, v1.0.86, fp16), stored in code/external/nvidia_models.

Nothing is reimplemented. We import and call, from their code:
  * export.safetensors_utils.load_safetensors        (network + weights)
  * qec.noise_model.NoiseModel.from_single_p          (25-param noise at uniform strength p)
  * qec.surface_code.memory_circuit.MemoryCircuit     (their exact circuit / detector order)
  * evaluation.logical_error_rate._build_stab_maps and PreDecoderMemoryEvalModule
    (detectors -> network -> pre_L + residual detectors)
and then follow run_inference_and_decode_pre_decoder_memory: PyMatching built from
circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
decodes the residual, and the final prediction is pre_L XOR matcher prediction.
Settings match their public defaults: code_rotation O1 (=XV), n_rounds = d, threshold
sampling with th_data = th_syn = 0, no correlated matching, fp16 autocast on CUDA.
Differences: no torch.compile / channels_last (speed only). On CPU the network runs in
fp32 (fp16 conv3d is not reliable on CPU); results may differ slightly from GPU fp16.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pymatching
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.abspath(os.path.join(_HERE, "..", ".."))
NV_CODE = os.path.join(_CODE, "external", "ising-decoding", "code")
NV_MODELS = os.path.join(_CODE, "external", "nvidia_models")
if NV_CODE not in sys.path:
    sys.path.insert(0, NV_CODE)

from export.safetensors_utils import load_safetensors  # noqa: E402
from qec.noise_model import NoiseModel  # noqa: E402
from qec.surface_code.memory_circuit import MemoryCircuit  # noqa: E402
from evaluation.logical_error_rate import (  # noqa: E402
    PreDecoderMemoryEvalModule, _build_stab_maps)

WEIGHTS = {
    "fast": "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors",
    "accurate": "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors",
}


def nvidia_circuit(d, p, rounds=None, basis="Z", rotation="XV"):
    """Their memory circuit exactly as datapipe_stim.py builds it for inference."""
    nm = NoiseModel.from_single_p(p)
    ph = float(nm.get_max_probability())
    mc = MemoryCircuit(distance=d, idle_error=ph, sqgate_error=ph, tqgate_error=ph,
                       spam_error=(2.0 / 3.0) * ph, n_rounds=rounds or d, basis=basis,
                       code_rotation=rotation, noise_model=nm, add_boundary_detectors=True)
    mc.set_error_rates()
    return mc.stim_circuit


class NvidiaDecoder:
    def __init__(self, d, p, model="fast", device=None, rounds=None, batch=2048):
        self.d, self.p, self.rounds = d, p, rounds or d
        self.batch = batch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.circuit = nvidia_circuit(d, p, self.rounds, "Z", "XV")
        dem = self.circuit.detector_error_model(decompose_errors=True,
                                                approximate_disjoint_errors=True)
        self.matcher = pymatching.Matching.from_detector_error_model(dem)
        self.weights = os.path.join(NV_MODELS, WEIGHTS[model])
        self._build(self.device)

    def _build(self, device):
        net, self.meta = load_safetensors(self.weights, model_id=None, device=str(device))
        fp16 = device.type == "cuda" and self.meta.get("quant_format") == "fp16"
        if not fp16:
            net = net.float()
        cfg = SimpleNamespace(
            distance=self.d, enable_fp16=fp16,
            test=SimpleNamespace(meas_basis_test="Z", th_data=0.0, th_syn=0.0,
                                 sampling_mode="threshold", n_rounds=self.rounds),
            data=SimpleNamespace(code_rotation="XV"))
        self.pipe = PreDecoderMemoryEvalModule(net.eval(), cfg, _build_stab_maps(self.d, "XV"),
                                               device).to(device).eval()
        self.device = device

    @torch.no_grad()
    def predecode(self, det):
        """Returns (pre_L (B,), residual detectors (B, n_det)) as uint8 numpy."""
        out = []
        for s in range(0, len(det), self.batch):
            x = torch.as_tensor(np.ascontiguousarray(det[s:s + self.batch]), dtype=torch.uint8)
            try:
                y = self.pipe(x.to(self.device))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("[nvidia] CUDA OOM, falling back to CPU fp32", file=sys.stderr)
                self._build(torch.device("cpu"))
                y = self.pipe(x)
            out.append(y.cpu().numpy())
        out = np.concatenate(out) if out else np.zeros((0, det.shape[1] + 1), np.uint8)
        return out[:, 0], out[:, 1:]

    def decode_numpy(self, det: np.ndarray) -> np.ndarray:
        pre_L, residual = self.predecode(det.astype(np.uint8))
        pm = np.asarray(self.matcher.decode_batch(residual), dtype=np.uint8).reshape(-1)
        return ((pre_L.astype(np.uint8) ^ pm) & 1).astype(bool).reshape(-1, 1)


def nvidia_fault_model(circuit):
    """qecrobust.dem.fault_model, but with approximate_disjoint_errors=True, which Stim requires
    for NVIDIA's PAULI_CHANNEL_2 noise. It only affects the priors p; H and L are unchanged."""
    import stim
    from .dem import fault_model as _fm
    dem = circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    shim = type("C", (), {"detector_error_model": lambda self, **kw: dem})()
    return _fm(shim)
