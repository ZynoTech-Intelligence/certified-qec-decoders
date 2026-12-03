"""Redo the d=7 t=3 guard LER cost at p=3e-3 (the original log was lost to a GPU OOM rerun).
Same seed and shots as script 11 (seed=5, 500k). Crash-safe: chunked, checkpoint after each chunk."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit
from qecrobust.guard3 import Guard3
from qecrobust.lange import LangeDecoder
d, p, N, CH = 7, 0.003, 500_000, 20_000
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.set_num_threads(10)
ck = ROOT / "results/guard3_d7_p3e-3_ckpt.json"
st = json.load(open(ck)) if ck.exists() else {"done": 0, "gnn": 0, "guard": 0}
dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
g = Guard3(fault_model(surface_code_circuit(d, 0.003)), verbose=False)
det, obs = surface_code_circuit(d, p).compile_detector_sampler(seed=5).sample(N, separate_observables=True)
for a in range(st["done"], N, CH):
    s, o = det[a:a+CH], obs[a:a+CH]
    net = dec.decode_numpy(s)
    st["gnn"] += int(np.any(net != o, 1).sum())
    st["guard"] += int(np.any(g.wrap(lambda x: net)(s) != o, 1).sum())
    st["done"] = a + len(s)
    json.dump(st, open(str(ck) + ".tmp", "w")); os.replace(str(ck) + ".tmp", ck)
    print(time.strftime("%H:%M:%S"), st, flush=True)
st.update(p=p, shots=N, gnn_ler=st["gnn"]/N, guard_ler=st["guard"]/N)
json.dump(st, open(ROOT / "results/guard3_d7_p3e-3.json", "w"), indent=1)
print("DONE", st, flush=True)
