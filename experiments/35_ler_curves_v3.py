"""LER(p) curves, version 3: at d=7 the sizes w = 3..10 use the direct stratified samples.

Same as 28_ler_curves_v2.py, except at d=7:
  * f_w for w = 3..10 (all three decoders) comes from the stratified direct simulation
    (31_stratified_d7.py, results/stratified_d7.json, samples drawn from the exact conditional law at
    p0 = 2e-4; 3e7 sets at w = 3, 4 and fewer above). These samples are larger than the first-order
    spectrum samples (2e6 at w = 4..6, 1e5 above) and are drawn from the exact law.
  * GNN w = 3: point = max(sampled 21/3e7, exact part of the 1,132 known triples); the lower end is the
    exact known-triple part (a strict lower bound), the upper end is the Wilson upper end.
  * MWPM w = 3 is sampled (0 of 3e7), not certified: point 0, Wilson upper end added to the band
    (round-2 review fix; earlier v3 treated it as an exact zero). The guarded GNN's w <= 3 zeros are exact.
  * w = 11..20 as in v2 (spectrum_lange_d7_tail.json); P(W > 20) added to the upper ends.
The f_w for w >= 3 are sampled point estimates with approximate Wilson bands, not bounds.
d=5 is unchanged (copied from the v2 output).
Outputs results/ler_curves_final.json (v2 kept as ler_curves_final_v2.json), results/ler_curves_v3.json
(same content) and ../draft/shared/ler_table.tex.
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
    h = z * np.sqrt(max(ph * (1 - ph), 0) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), c + h


R = ROOT / "results"
v2 = R / "ler_curves_final_v2.json"
if not v2.exists():
    shutil.copy(R / "ler_curves_final.json", v2)
old = json.load(open(v2))
corr = json.load(open(R / "ler_curves_corrected.json"))
st = json.load(open(R / "stratified_d7.json"))
P_TABLE = [1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3]
P_FINE = list(np.exp(np.linspace(np.log(1e-5), np.log(2e-3), 121)))
KEYS = ("MWPM", "GNN", "GNN+guard")
d, t = 7, 3
tail = json.load(open(R / "spectrum_lange_d7_tail.json"))
fw = {k: {} for k in KEYS}  # w -> (fails, n)
for w, a in st["strata"].items():
    b = a["0.0002"]  # weights are exactly 1 at p0
    for k in KEYS:
        fw[k][int(w)] = (b["n_fail"][k], a["n"])
for k in KEYS:
    for w, v in tail["f"][k].items():
        fw[k][int(w)] = (round(v * tail["M"]), tail["M"])
wmax = max(fw["MWPM"])
f2 = corr["7"]["f2"]
q = fault_model(surface_code_circuit(7, 0.001)).p
q = q / q.sum()
T = np.array(json.load(open(R / "triples_lange_d7_all.json")))
p1, p2, p3 = q.sum(), (q ** 2).sum(), (q ** 3).sum()
e3 = (p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6
e3_lb = float(np.sum(q[T[:, 0]] * q[T[:, 1]] * q[T[:, 2]]) / e3)
print(f"f3 known-triple lower bound (1,132 triples) {e3_lb:.3e}; sampled {fw['GNN'][3][0]}/{fw['GNN'][3][1]}")


def row(p):
    pr = fault_model(surface_code_circuit(d, p)).p
    P = np.zeros(len(pr) + 1)
    P[0] = 1.0
    n = 0
    for x in pr:
        n += 1
        P[1:n + 1] = P[1:n + 1] * (1 - x) + P[:n] * x
        P[0] *= 1 - x
    rest = float(P[wmax + 1:].sum())
    r = {"p": float(p), "floor": float(P[2] * f2), "tail_rest": rest, "mass_w_ge_10": float(P[10:].sum())}
    for k in KEYS:
        mid = lo = hi = 0.0
        for w in range(3, wmax + 1):
            if k == "GNN+guard" and w <= t:
                continue  # exact zero by Proposition guard3
            # MWPM w = 3: sampled (0 failures in 3e7), not certified; point 0, Wilson upper end in the band
            kf, n_ = fw[k][w]
            f = kf / n_
            a, b = wilson(kf, n_)
            if k == "GNN" and w == 3:
                f, a, b = max(f, e3_lb), e3_lb, max(b, e3_lb)
                r["triple_term"] = float(P[3] * f)
                r["known_triple_term"] = float(P[3] * e3_lb)
            mid += P[w] * f; lo += P[w] * a; hi += P[w] * b
        if k == "GNN":
            mid += P[2] * f2; lo += P[2] * f2; hi += P[2] * f2
        hi += rest
        r[k], r[k + "_lo"], r[k + "_hi"] = float(mid), float(lo), float(hi)
        r[k + "_w_ge_10_part"] = float(sum(P[w] * fw[k][w][0] / fw[k][w][1] for w in range(10, wmax + 1)))
    return r


rows = [row(p) for p in P_TABLE]
fine = [row(p) for p in P_FINE]


def cross(rows, a, b):
    p = np.log([r["p"] for r in rows])
    s = np.log([r[a] for r in rows]) - np.log([r[b] for r in rows])
    for i in range(len(p) - 1):
        if s[i] * s[i + 1] < 0:
            return float(np.exp(p[i] + s[i] / (s[i] - s[i + 1]) * (p[i + 1] - p[i])))
    return None


for r in fine:
    r["bulk"] = r["GNN"] - r["floor"]
xc = {"point": cross(fine, "GNN", "MWPM"),
      "gnn_lo_vs_mwpm_hi": cross(fine, "GNN_lo", "MWPM_hi"),
      "gnn_hi_vs_mwpm_lo": cross(fine, "GNN_hi", "MWPM_lo"),
      "pair_term_equals_rest": cross(fine, "floor", "bulk")}
for r in rows:
    print(f"p={r['p']:.0e}: MWPM {r['MWPM']:.3e} [{r['MWPM_lo']:.2e},{r['MWPM_hi']:.2e}] GNN {r['GNN']:.3e} "
          f"[{r['GNN_lo']:.2e},{r['GNN_hi']:.2e}] guard {r['GNN+guard']:.3e} GNN/MWPM {r['GNN']/r['MWPM']:.3g} "
          f"(band ratio {r['GNN_lo']/r['MWPM_hi']:.3g}..{r['GNN_hi']/r['MWPM_lo']:.3g}) G/MWPM "
          f"{r['GNN+guard']/r['MWPM']:.3g} pair share {r['floor']/r['GNN']:.1%} triple share "
          f"{r['triple_term']/r['GNN']:.1%} w>=10 part of MWPM {r['MWPM_w_ge_10_part']/r['MWPM']:.1%}")
print("d=7 crossover:", xc)
out = {"5": old["5"], "7": {"f2": f2, "wmax": wmax, "rows": rows, "fine": fine, "crossover": xc,
                            "f3_known_lb_1132": e3_lb,
                            "source": "35_ler_curves_v3.py: w=3..10 from stratified_d7.json"}}
json.dump(out, open(R / "ler_curves_final.json", "w"), indent=1)
json.dump(out, open(R / "ler_curves_v3.json", "w"), indent=1)


def sci(x):
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def psci(x):
    m, e = f"{x:.0e}".split("e")
    return f"$10^{{{int(e)}}}$" if m == "1" else f"${m}\\times10^{{{int(e)}}}$"


lines = [r"\begin{table}[ht]", r"  \centering",
         r"  \caption{Logical error rate from \cref{eq:spectrum}, summed up to $w=" + str(wmax)
         + r"$ at $d=7$ and $w=" + str(out['5']['wmax']) + r"$ at $d=5$, with approximate 95\% bands in brackets "
         r"(values behind \cref{fig:ler}). The upper ends include the remaining mass $P(W>w_{\max})$ as certain failure. "
         r"At $d=7$, $f_3,\dots,f_{10}$ come from the direct stratified samples (\cref{sec:res-direct}); the lower end of the GNN "
         r"band uses only the exact part of the 1,132 known failing triples for $f_3$. "
         r"MWPM's $f_3$ at $d=7$ is sampled (0 failures in $3\times10^7$ triples), so its upper end includes the Wilson "
         r"upper end of that stratum; the guarded GNN's $f_1,f_2,f_3$ are exact zeros (\cref{prop:guard3}). "
         r"Point values agree with those of \cref{tab:direct}; bands differ slightly because \cref{tab:direct} uses the Wilson "
         r"lower end for the GNN's $f_3$ instead of the known-triple bound and adds $P(W>10)$ as failure instead of the "
         r"$w=11$ to 20 terms (so upper ends can differ in the third digit). "
         r"``Pairs'' is the exact part from the certified failing pairs of the plain GNN. All $f_w$ with $w\ge3$ are "
         r"sampled point estimates, not bounds.}",
         r"  \label{tab:ler-full}", r"  \small", r"  \resizebox{\textwidth}{!}{\begin{tabular}{rrllll}",
         r"    \toprule", r"    $d$ & $p$ & MWPM & GNN & GNN + guard & pairs \\", r"    \midrule"]
for dd in ("5", "7"):
    if dd == "7":
        lines.append(r"    \midrule")
    for r in out[dd]["rows"]:
        cells = [f"{sci(r[k])} [{sci(r[k+'_lo'])}, {sci(r[k+'_hi'])}]" for k in KEYS]
        lines.append(f"    {dd} & {psci(r['p'])} & " + " & ".join(cells) + f" & {sci(r['floor'])} \\\\")
lines += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]
open(ROOT.parent / "draft/shared/ler_table.tex", "w").write("\n".join(lines) + "\n")
print("wrote ler_table.tex")
