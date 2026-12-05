"""Trace numbers quoted in the paper that had no stored source (review 6, item 8), and summarise the
guard's per-shot changes inside the stratified d=7 simulation (optional experiment d).

Writes results/traced_numbers.json with:
  * prob_ratio_max_min / weight_ratio_max_min: spread of fault probabilities p_j and of matching weights
    log((1-p_j)/p_j) in the uniform model at p=1e-3 (d=5, 7);
  * phi2: exact first-order phi_2 of the GNN (from ler_curves_corrected.json);
  * mwpm_share_w_ge_10_at_2e-3: share of MWPM's computed d=7 rate from shots with >= 10 faults;
  * poisson_pair_crossover: p at which (t+1)!/2 * phi2 / (phi_{t+1} (Lambda p)^{t-1}) = 1 at d=5, 7
    (phi_{t+1} at d=7 from the stratified samples and from the earlier first-order samples);
  * guard_changes_stratified: per stratum w, the number of sampled fault sets on which the guard changed
    the GNN's answer, and how many of those changes fixed or broke the answer (from the counts in
    stratified_d7.json at p0 = 2e-4, where every weight is exactly 1);
  * exact-distance search size and the table build times of three runs.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

R = ROOT / "results"
out = {}
for d in (5, 7):
    p = fault_model(surface_code_circuit(d, 1e-3)).p
    w = np.log((1 - p) / p)
    out[f"d{d}"] = {"N": int(len(p)), "Lambda": float(p.sum() / 1e-3),
                    "prob_ratio_max_min": float(p.max() / p.min()),
                    "weight_ratio_max_min": float(w.max() / w.min()),
                    "p_over_pmin_values": sorted(set(np.round(p / p.min(), 3).tolist()))[:20]}
corr = json.load(open(R / "ler_curves_corrected.json"))
out["phi2"] = {d: corr[d]["f2"] for d in corr}
ler = json.load(open(R / "ler_curves_final.json"))
r = [x for x in ler["7"]["rows"] if abs(x["p"] - 2e-3) < 1e-9][0]
out["mwpm_share_w_ge_10_at_2e-3"] = r["MWPM_w_ge_10_part"] / r["MWPM"]
st = json.load(open(R / "stratified_d7.json"))
sp = json.load(open(R / "spectrum_lange_d5.json"))
phi = {"d5_phi3": sp["f"]["GNN"]["3"],
       "d7_phi4_stratified": st["strata"]["4"]["0.0002"]["n_fail"]["GNN"] / st["strata"]["4"]["n"],
       "d7_phi4_first_order": json.load(open(R / "spectrum_lange_d7_merged.json"))["f"]["GNN"]["4"]}
out["phi_bulk"] = phi


def cross(t, phi2, phit1, lam):
    from math import factorial
    # (t+1)!/2 * phi2 / (phit1 (lam p)^(t-1)) = 1
    return (factorial(t + 1) / 2 * phi2 / phit1) ** (1 / (t - 1)) / lam


out["poisson_pair_crossover"] = {
    "d5": cross(2, out["phi2"]["5"], phi["d5_phi3"], out["d5"]["Lambda"]),
    "d7_stratified_phi4": cross(3, out["phi2"]["7"], phi["d7_phi4_stratified"], out["d7"]["Lambda"]),
    "d7_first_order_phi4": cross(3, out["phi2"]["7"], phi["d7_phi4_first_order"], out["d7"]["Lambda"]),
    "d7_curve_pair_term_equals_rest": ler["7"]["crossover"]["pair_term_equals_rest"]}
g = {}
for w, a in sorted(st["strata"].items(), key=lambda x: int(x[0])):
    b = a["0.0002"]
    ch, dg = b["guard_changed"], b["GNN+guard"] - b["GNN"]
    g[w] = {"n": a["n"], "changed": ch, "fixed": (ch - dg) / 2, "broken": (ch + dg) / 2,
            "gnn_fail": b["GNN"], "guard_fail": b["GNN+guard"]}
out["guard_changes_stratified"] = g
out["guard_changes_total"] = {k: sum(v[k] for v in g.values()) for k in ("n", "changed", "fixed", "broken")}
ed = json.load(open(R / "exact_distance_uniform_d7_w6.json"))
out["exact_distance_uniform_d7"] = {k: ed[k] for k in ("nodes", "total_s", "T2_keys", "T2_build_s")}
tm = json.load(open(R / "timing.json"))
out["table_build_s"] = {"exact_distance_log": ed["T2_build_s"], "guard3_d7_log": 11,
                        "timing_json": {k: v for k, v in tm.items() if "build" in k} if isinstance(tm, dict) else None}
print(json.dumps(out, indent=1))
json.dump(out, open(R / "traced_numbers.json", "w"), indent=1)
