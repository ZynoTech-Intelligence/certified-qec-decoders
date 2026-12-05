"""LER at d=7 near the crossover from the stratified direct simulation (31_stratified_d7.py).

LER(p) = sum_w P(W=w;p) f_w(p). P exact (Poisson-binomial). w<=2 exact; w=3..10 sampled (weighted means;
weights are 1 within 1e-3, Wilson intervals use the Kish effective size). GNN w=3: the point and lower end
are at least the exact contribution of the 1,132 known failing triples. Upper ends add P(W>10) as certain
failure. Ratio intervals: parametric bootstrap over the joint (GNN, MWPM) outcome counts of each stratum
(4,000 draws). Output results/stratified_d7_summary.json and draft/shared/stratified_table.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

PAIRS = [[38, 839], [39, 839], [92, 1530], [897, 1038], [2728, 5508], [3469, 4354], [3469, 4570], [3470, 3664]]


def wilson(k, n, z=1.96):
    if n <= 0:
        return 0.0, 1.0
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(max(ph * (1 - ph), 0) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


src = ROOT / "results/stratified_d7.json"
st = json.load(open(src if src.exists() else ROOT / "results/stratified_d7_ckpt.json"))
trip = np.array(json.load(open(ROOT / "results/triples_lange_d7_all.json")))
old = json.load(open(ROOT / "results/ler_curves_final.json"))["7"]
rng = np.random.default_rng(0)
out = {"complete": src.exists(), "rows": []}
for ps in sorted(st["exact12"], key=float):
    p = float(ps)
    pr = fault_model(surface_code_circuit(7, p)).p
    r = pr / (1 - pr)
    P = np.zeros(len(pr) + 1); P[0] = 1.0
    for i, x in enumerate(pr):
        P[1:i + 2] = P[1:i + 2] * (1 - x) + P[:i + 1] * x
        P[0] *= 1 - x
    E = np.zeros(4); E[0] = 1
    for x in r:
        E[1:] = E[1:] + x * E[:-1]
    f2g = sum(r[a] * r[b] for a, b in PAIRS) / E[2]
    f2m = sum(r[a] * r[b] for a, b in st["exact12"][ps]["mwpm_w2_fail_sets"]) / E[2]
    f3lb = float(np.sum(r[trip[:, 0]] * r[trip[:, 1]] * r[trip[:, 2]]) / E[3])
    row = {"p": p, "P_W": {w: float(P[w]) for w in range(0, 11)}, "tail_gt10": float(P[11:].sum()), "strata": {}}
    tot = {k: [0.0, 0.0, 0.0] for k in ("GNN", "GNN+guard", "MWPM")}
    tot["GNN"] = [P[2] * f2g] * 3
    tot["MWPM"] = [P[2] * f2m] * 3
    boot = {"GNN": np.full(4000, P[2] * f2g), "MWPM": np.full(4000, P[2] * f2m), "GNN+guard": np.zeros(4000)}
    for w, a in sorted(st["strata"].items(), key=lambda x: int(x[0])):
        w = int(w); b = a[ps]
        neff = b["sw"] ** 2 / b["sw2"]
        srow = {"n": a["n"], "n_eff": neff}
        for k in ("GNN", "GNN+guard", "MWPM"):
            f = b[k] / b["sw"]
            lo, hi = wilson(f * neff, neff)
            if k == "GNN" and w == 3:
                f, lo, hi = max(f, f3lb), max(lo, f3lb), max(hi, f3lb)
            if k == "GNN+guard" and w == 3:
                lo = hi = 0.0  # exact zero by Proposition guard3 (0 sampled failures as well)
            srow[k] = {"f": f, "lo": lo, "hi": hi, "fails": b["n_fail"][k]}
            tot[k][0] += P[w] * f; tot[k][1] += P[w] * lo; tot[k][2] += P[w] * hi
        # bootstrap over joint outcome categories
        n = a["n"]
        pj = np.array([b["both"], b["gnn_only"], b["mwpm_only"]]) / b["sw"]
        pj = np.append(pj, max(0.0, 1 - pj.sum()))
        draws = rng.multinomial(n, pj, size=4000) / n
        fg = draws[:, 0] + draws[:, 1]
        if w == 3:
            fg = np.maximum(fg, f3lb)
        boot["GNN"] += P[w] * fg
        boot["MWPM"] += P[w] * (draws[:, 0] + draws[:, 2])
        boot["GNN+guard"] += P[w] * rng.binomial(n, b["GNN+guard"] / b["sw"], 4000) / n
        row["strata"][w] = srow
    for k in tot:
        tot[k][2] += row["tail_gt10"]
        row[k] = {"ler": tot[k][0], "lo": tot[k][1], "hi": tot[k][2]}
    rg = boot["GNN"] / np.maximum(boot["MWPM"], 1e-300)
    rgd = boot["GNN+guard"] / np.maximum(boot["MWPM"], 1e-300)
    row["ratio_gnn_mwpm"] = {"point": tot["GNN"][0] / tot["MWPM"][0], "lo": float(np.percentile(rg, 2.5)),
                             "hi": float(np.percentile(rg, 97.5)), "p_gnn_worse": float(np.mean(rg > 1))}
    row["ratio_guard_mwpm"] = {"point": tot["GNN+guard"][0] / tot["MWPM"][0], "lo": float(np.percentile(rgd, 2.5)),
                               "hi": float(np.percentile(rgd, 97.5))}
    row["pair_term"] = P[2] * f2g
    row["known_triple_term"] = P[3] * f3lb
    cand = [x for x in old["rows"] + old["fine"] if abs(np.log(x["p"] / p)) < 0.02]
    if cand:
        row["spectrum_model"] = {k: cand[0][k] for k in ("MWPM", "GNN", "GNN+guard")}
    out["rows"].append(row)
    print(f"p={p:.1e}: MWPM {tot['MWPM'][0]:.3e} [{tot['MWPM'][1]:.2e},{tot['MWPM'][2]:.2e}]  GNN {tot['GNN'][0]:.3e} "
          f"[{tot['GNN'][1]:.2e},{tot['GNN'][2]:.2e}]  guard {tot['GNN+guard'][0]:.3e}  GNN/MWPM "
          f"{row['ratio_gnn_mwpm']['point']:.2f} [{row['ratio_gnn_mwpm']['lo']:.2f},{row['ratio_gnn_mwpm']['hi']:.2f}] "
          f"P(GNN worse) {row['ratio_gnn_mwpm']['p_gnn_worse']:.3f}  guard/MWPM {row['ratio_guard_mwpm']['point']:.2f} "
          f"[{row['ratio_guard_mwpm']['lo']:.2f},{row['ratio_guard_mwpm']['hi']:.2f}]  model: {row.get('spectrum_model')}")
json.dump(out, open(ROOT / "results/stratified_d7_summary.json", "w"), indent=1)


def sci(x):
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


L = [r"\begin{tabular}{lllll}", r"\toprule",
     r"$p$ & MWPM & GNN & GNN + guard & GNN/MWPM \\", r"\midrule"]
for row in out["rows"]:
    c = [f"{sci(row[k]['ler'])} [{sci(row[k]['lo'])}, {sci(row[k]['hi'])}]" for k in ("MWPM", "GNN", "GNN+guard")]
    q = row["ratio_gnn_mwpm"]
    L.append(f"{sci(row['p'])} & " + " & ".join(c) + f" & {q['point']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/stratified_table.tex", "w").write("\n".join(L) + "\n")
