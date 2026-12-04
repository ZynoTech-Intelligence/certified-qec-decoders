"""LER(p) curves, version 2: the sum over w is no longer truncated at w = 9.

LER(p) = sum_w P(W=w; p) f_w with
  * P(W=w; p) exact (Poisson-binomial dynamic program over all N faults, no truncation of the mass);
  * f_w as in 14_ler_curves_with_ci.py for w <= 9 (spectrum_lange_d{5,7}*.json);
  * f_w for w = 10..W_max sampled with 12_failure_spectrum.py (spectrum_lange_d{d}_tail.json, 1e5 sets per w);
  * the remaining mass P(W > W_max) is added to the upper end of every band with f = 1 (a strict bound),
    and reported as "tail_rest". The point value omits it.
Bands: per-size 95% Wilson ends added up (approximate; see paper). At d=7 the GNN w=3 term uses the
exact lower bound from the 594 known failing triples (lower end and point) and the Wilson upper end.
Also computes, on a fine p grid, the d=7 crossover GNN = MWPM for the point curves and for the band ends.
Outputs results/ler_curves_final.json (old file kept as ler_curves_final_v1.json) and
../draft/shared/ler_table.tex.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), c + h


R = ROOT / "results"
v1 = R / "ler_curves_final_v1.json"
if not v1.exists():
    shutil.copy(R / "ler_curves_final.json", v1)
corr = json.load(open(R / "ler_curves_corrected.json"))
P_TABLE = [1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3]
P_FINE = list(np.exp(np.linspace(np.log(1e-5), np.log(2e-3), 121)))
KEYS = ("MWPM", "GNN", "GNN+guard")
out = {}
for d, fname in [(5, "spectrum_lange_d5.json"), (7, "spectrum_lange_d7_merged.json")]:
    t = (d - 1) // 2
    sp = json.load(open(R / fname))
    tail = json.load(open(R / f"spectrum_lange_d{d}_tail.json"))
    M0, Mw = sp["M"], {int(k): v for k, v in sp.get("M_w", {}).items()}
    fw = {k: {int(w): (v, Mw.get(int(w), M0)) for w, v in sp["f"][k].items()} for k in KEYS}
    for k in KEYS:
        for w, v in tail["f"][k].items():
            fw[k][int(w)] = (v, tail["M"])
    wmax = max(fw["MWPM"])
    f2 = corr[str(d)]["f2"]
    e3_lb = None
    q = fault_model(surface_code_circuit(d, 0.001)).p
    q = q / q.sum()
    if d == 7:
        T = np.array(json.load(open(R / "triples_lange_d7.json")))
        p1, p2, p3 = q.sum(), (q ** 2).sum(), (q ** 3).sum()
        e3 = (p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6
        e3_lb = float(np.sum(q[T[:, 0]] * q[T[:, 1]] * q[T[:, 2]]) / e3)

    def row(p):
        pr = fault_model(surface_code_circuit(d, p)).p
        P = np.zeros(len(pr) + 1)
        P[0] = 1.0
        n = 0
        for x in pr:  # exact Poisson-binomial, full support
            n += 1
            P[1:n + 1] = P[1:n + 1] * (1 - x) + P[:n] * x
            P[0] *= 1 - x
        rest = float(P[wmax + 1:].sum())
        r = {"p": float(p), "floor": float(P[2] * f2), "tail_rest": rest,
             "mass_w_ge_10": float(P[10:].sum())}
        for k in KEYS:
            mid = lo = hi = 0.0
            for w in range(1, wmax + 1):
                if w <= 2 or (k != "GNN" and w <= t):
                    continue
                f, n_ = fw[k][w]
                a, b = wilson(round(f * n_), n_)
                if k == "GNN" and d == 7 and w == 3:
                    mid += P[w] * e3_lb; lo += P[w] * e3_lb; hi += P[w] * max(b, e3_lb)
                    continue
                mid += P[w] * f; lo += P[w] * a; hi += P[w] * b
            if k == "GNN":
                mid += P[2] * f2; lo += P[2] * f2; hi += P[2] * f2
            hi += rest
            r[k], r[k + "_lo"], r[k + "_hi"] = float(mid), float(lo), float(hi)
            r[k + "_w_ge_10_part"] = float(sum(P[w] * fw[k][w][0] for w in range(10, wmax + 1)))
        return r

    rows = [row(p) for p in P_TABLE]
    grid = P_FINE if d == 7 else list(np.exp(np.linspace(np.log(1e-6), np.log(2e-3), 121)))
    fine = [row(p) for p in grid]
    for r in rows:
        print(f"d={d} p={r['p']:.0e}: MWPM {r['MWPM']:.3e} [{r['MWPM_lo']:.2e},{r['MWPM_hi']:.2e}] "
              f"GNN {r['GNN']:.3e} [{r['GNN_lo']:.2e},{r['GNN_hi']:.2e}] guard {r['GNN+guard']:.3e} "
              f"[{r['GNN+guard_lo']:.2e},{r['GNN+guard_hi']:.2e}] GNN/MWPM {r['GNN']/r['MWPM']:.3g} "
              f"G/MWPM {r['GNN+guard']/r['MWPM']:.3g} w>=10 part of MWPM {r['MWPM_w_ge_10_part']/r['MWPM']:.2%} "
              f"rest {r['tail_rest']:.1e}", flush=True)
    out[str(d)] = {"f2": f2, "wmax": wmax, "rows": rows, "fine": fine}

# crossover at d=7 on the fine grid (log-log interpolation between neighbouring grid points)
def cross(rows, a, b):
    p = np.log([r["p"] for r in rows])
    s = np.log([r[a] for r in rows]) - np.log([r[b] for r in rows])
    for i in range(len(p) - 1):
        if s[i] * s[i + 1] < 0:
            return float(np.exp(p[i] + s[i] / (s[i] - s[i + 1]) * (p[i + 1] - p[i])))
    return None


for d in ("5", "7"):
    fine = out[d]["fine"]
    for r in fine:
        r["bulk"] = r["GNN"] - r["floor"]
    xc = {"point": cross(fine, "GNN", "MWPM"),
          "gnn_lo_vs_mwpm_hi": cross(fine, "GNN_lo", "MWPM_hi"),
          "gnn_hi_vs_mwpm_lo": cross(fine, "GNN_hi", "MWPM_lo"),
          "pair_term_equals_rest": cross(fine, "floor", "bulk")}
    out[d]["crossover"] = xc
    print(f"d={d} crossover:", xc)
json.dump(out, open(R / "ler_curves_final.json", "w"), indent=1)


def sci(x):
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


lines = [r"\begin{table}[h]", r"  \centering",
         r"  \caption{Logical error rate from \cref{eq:spectrum}, summed up to $w=" + str(out['7']['wmax'])
         + r"$ at $d=7$ and $w=" + str(out['5']['wmax']) + r"$ at $d=5$, with approximate 95\% bands in brackets "
         r"(values behind \cref{fig:ler}). The upper ends include the remaining mass $P(W>w_{\max})$ as certain failure. "
         r"At $d=7$ the GNN values are lower bounds (only the 594 known failing triples enter $f_3$). "
         r"``Pairs'' is the exact part from the certified failing pairs of the plain GNN.}",
         r"  \label{tab:ler-full}", r"  \small", r"  \resizebox{\textwidth}{!}{\begin{tabular}{rrllll}",
         r"    \toprule", r"    $d$ & $p$ & MWPM & GNN & GNN + guard & pairs \\", r"    \midrule"]
for d in ("5", "7"):
    if d == "7":
        lines.append(r"    \midrule")
    for r in out[d]["rows"]:
        cells = [f"{sci(r[k])} [{sci(r[k+'_lo'])}, {sci(r[k+'_hi'])}]" for k in KEYS]
        lines.append(f"    {d} & {sci(r['p'])} & " + " & ".join(cells) + f" & {sci(r['floor'])} \\\\")
lines += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]
open(ROOT.parent / "draft/shared/ler_table.tex", "w").write("\n".join(lines) + "\n")
print("wrote ler_table.tex")
