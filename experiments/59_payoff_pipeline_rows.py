"""Phase 4: append the 'pair-certified network + Guard3' rows to draft/shared/payoff_table.tex.
Run after 47b_triple_summary.py (which writes the table) and 53_phase4_stats.py (pipeline ratios computed from the
per-set flags of 49_strat_flags.py, so network, guard and MWPM are compared on identical sets).
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
T = ROOT.parent / "draft/shared/payoff_table.tex"
st = json.load(open(ROOT / "results/phase4_stats.json"))["stratified"]
L = [x for x in open(T).read().splitlines() if "Guard3" not in x and x not in (r"\bottomrule", r"\end{tabular}")]
for tag in st["tags"]:
    if tag.startswith("s"):
        v = st["ratio"][tag + "+G3"]
        cells = [f"{v[p]['point']:.2f} [{v[p]['ci'][0]:.2f}, {v[p]['ci'][1]:.2f}]" for p in ("0.00015", "0.0002", "0.0003")]
        L.append(f"pair-certified + Guard3 ({tag})$^{{\\dagger}}$ & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(T, "w").write("\n".join(L) + "\n")
print(open(T).read())
