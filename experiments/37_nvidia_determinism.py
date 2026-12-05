"""Determinism check of the NVIDIA certificates (review 5, M5).

Re-evaluates every failing pair of the NVIDIA pipelines (d=5: Fast 450, Accurate 281; d=7: Fast (136, 818))
and 20,000 random pairs per (d, model) with: GPU fp16 at batch sizes 1, 7 and 1024 (released setting),
GPU fp32 at batch 1024, and CPU fp32 at batch 1024. Reports, per run, how many of the certified failing pairs
are still failures and how many predictions differ from the GPU fp16 batch-1024 run.
Output: results/nvidia_determinism.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import qecrobust.nvidia as nv  # noqa: E402
from qecrobust.nvidia import NvidiaDecoder, nvidia_fault_model  # noqa: E402


class Fp32Decoder(NvidiaDecoder):
    def _build(self, device):
        meta_fmt = None
        net, self.meta = nv.load_safetensors(self.weights, model_id=None, device=str(device))
        net = net.float()
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            distance=self.d, enable_fp16=False,
            test=SimpleNamespace(meas_basis_test="Z", th_data=0.0, th_syn=0.0,
                                 sampling_mode="threshold", n_rounds=self.rounds),
            data=SimpleNamespace(code_rotation="XV"))
        self.pipe = nv.PreDecoderMemoryEvalModule(net.eval(), cfg, nv._build_stab_maps(self.d, "XV"),
                                                  device).to(device).eval()
        self.device = device


rng = np.random.default_rng(0)
p = 0.003
out = {}
for d in (5, 7):
    bad = json.load(open(ROOT / f"results/nvidia_d{d}_pairs.json"))
    for model, key in (("fast", "Fast"), ("accurate", "Accurate")):
        fail = np.array(bad[key], dtype=int).reshape(-1, 2)
        dec = NvidiaDecoder(d, p, model=model, device="cuda")
        fm = nvidia_fault_model(dec.circuit)
        Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
        rand = np.sort(np.stack([rng.choice(fm.num_faults, 2, replace=False) for _ in range(20_000)]), 1)
        sets = np.concatenate([fail, rand]) if len(fail) else rand
        s = np.bitwise_xor.reduce(Ht[sets], 1).astype(np.uint8)
        y = np.bitwise_xor.reduce(Lt[sets], 1)[:, 0].astype(bool)
        runs = {}
        for b in (1024, 7, 1):
            dec.batch = b
            runs[f"gpu_fp16_b{b}"] = dec.decode_numpy(s)[:, 0]
        del dec; torch.cuda.empty_cache()
        d32 = Fp32Decoder(d, p, model=model, device="cuda"); d32.batch = 1024
        runs["gpu_fp32_b1024"] = d32.decode_numpy(s)[:, 0]
        del d32; torch.cuda.empty_cache()
        dc = Fp32Decoder(d, p, model=model, device="cpu"); dc.batch = 1024
        runs["cpu_fp32_b1024"] = dc.decode_numpy(s)[:, 0]
        ref = runs["gpu_fp16_b1024"]
        nf = len(fail)
        res = {"certified_failing_pairs": nf, "random_pairs": len(rand), "runs": {}}
        for k, v in runs.items():
            res["runs"][k] = {"failing_pairs_still_failing": int(np.sum(v[:nf] != y[:nf])),
                              "random_pairs_failing": int(np.sum(v[nf:] != y[nf:])),
                              "prediction_changes_vs_gpu_fp16_b1024": int(np.sum(v != ref))}
        if d == 7 and key == "Fast":
            res["pair_136_818"] = {k: bool(v[0] != y[0]) for k, v in runs.items()}
        out[f"d{d}_{key}"] = res
        print(d, key, json.dumps(res), flush=True)
        json.dump(out, open(ROOT / "results/nvidia_determinism.json", "w"), indent=1)
