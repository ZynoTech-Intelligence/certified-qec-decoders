"""Final LER(p) curves with 95% Wilson bands.
LER(p) = sum_w P(|e|=w;p) f_w. f_w sampled (Wilson interval from k = f_w * M_w hits);
GNN weight-2 term exact from certificates; guard and MWPM have f_1 = f_2 = 0 (certified)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), c + h


out = {}
corr = json.load(open(ROOT / "results/ler_curves_corrected.json"))
for d, fname in [(5, "spectrum_lange_d5.json"), (7, "spectrum_lange_d7_merged.json")]:
    sp = json.load(open(ROOT / "results" / fname))
    M0, Mw = sp["M"], {int(k): v for k, v in sp.get("M_w", {}).items()}
    f2 = corr[str(d)]["f2"]
    ws = sorted(int(w) for w in sp["f"]["MWPM"])
    e3_lb = None
    tf = ROOT / "results/triples_lange_d7.json"
    if d == 7 and tf.exists():
        q = fault_model(surface_code_circuit(d, 0.001)).p
        q = q / q.sum()
        T = np.array(json.load(open(tf)))
        p1, p2, p3 = q.sum(), (q ** 2).sum(), (q ** 3).sum()
        e3 = (p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6  # elementary symmetric polynomial, degree 3
        e3_lb = float(np.sum(q[T[:, 0]] * q[T[:, 1]] * q[T[:, 2]]) / e3)
        print(f"d=7: {len(T)} known failing triples -> f_3 >= {e3_lb:.3e}")
    rows = []
    for p in [1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3]:
        pr = fault_model(surface_code_circuit(d, p)).p
        P = np.zeros(max(ws) + 2); P[0] = 1
        for x in pr:
            P[1:] = P[1:] * (1 - x) + P[:-1] * x
            P[0] *= 1 - x
        r = {"p": p, "floor": float(P[2] * f2)}
        for k in ("MWPM", "GNN", "GNN+guard"):
            mid = lo = hi = 0.0
            t = (d - 1) // 2
            for w in ws:
                if w <= 2 or (k != "GNN" and w <= t):
                    continue  # exact 0: MWPM and guard correct all w <= t (theory + certificate)
                if k == "GNN" and w == 3 and d == 7 and e3_lb is not None:
                    a, b = wilson(round(sp["f"][k]["3"] * M0), M0)
                    mid += P[w] * e3_lb; lo += P[w] * e3_lb; hi += P[w] * max(b, e3_lb)
                    continue
                n = Mw.get(w, M0)
                f = sp["f"][k][str(w)]
                a, b = wilson(round(f * n), n)
                mid += P[w] * f; lo += P[w] * a; hi += P[w] * b
            if k == "GNN":
                mid += P[2] * f2; lo += P[2] * f2; hi += P[2] * f2
            r[k], r[k + "_lo"], r[k + "_hi"] = float(mid), float(lo), float(hi)
        rows.append(r)
        print(f"d={d} p={p:.0e}: MWPM {r['MWPM']:.2e} [{r['MWPM_lo']:.1e},{r['MWPM_hi']:.1e}]  "
              f"GNN {r['GNN']:.2e} [{r['GNN_lo']:.1e},{r['GNN_hi']:.1e}]  guard {r['GNN+guard']:.2e}  "
              f"GNN/MWPM {r['GNN']/r['MWPM']:.2f}", flush=True)
    out[str(d)] = {"f2": f2, "rows": rows}
json.dump(out, open(ROOT / "results/ler_curves_final.json", "w"), indent=1)
