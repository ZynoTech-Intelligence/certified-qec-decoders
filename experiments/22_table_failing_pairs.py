"""Write the LaTeX table of all 35 certified failing pairs of Lange's GNN (Appendix E)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = json.load(open(ROOT / "results/failing_sets_analysis.json"))
ab = {"multi": "M", "space-time": "ST", "space-like": "S", "time-like": "T", "boundary": "B"}
lines = []
for d in (5, 7):
    for k, x in enumerate(r[f"lange_d{d}_pairs"]["rows"], 1):
        a, b = x["faults"]
        ta, tb = (ab[t] for t in x["types"])
        rounds = ",".join(map(str, x["rounds"]))
        pred = 1 - x["true_flip"]
        lines.append(f"    {d} & {k} & ({a}, {b}) & {ta}, {tb} & {x['n_det'][0]}, {x['n_det'][1]} & "
                     f"{'yes' if x['share_detector'] else 'no'} & {x['syndrome_weight']} & {rounds} & "
                     f"{x['true_flip']} & {pred} & ${x['logit']:+.2f}$ \\\\")
    if d == 5:
        lines.append("    \\midrule")
open(ROOT.parent / "draft/failing_pairs_rows.tex", "w").write("\n".join(lines) + "\n")
print(len(lines))
