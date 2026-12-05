"""Writes draft/shared/mwpm_guard_table.tex from results/mwpm_guard.json (script 32)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results/mwpm_guard.json"))
plain = {("lange_d5", "w2", "GNN"): 27, ("lange_d7", "w2", "GNN"): 8, ("lange_d7", "w3_known", "GNN"): 594,
         ("nvidia_d5", "w2", "PyMatching"): 588, ("nvidia_d5", "w2", "Fast"): 450, ("nvidia_d5", "w2", "Accurate"): 281}
lab = {"lange_d5": "Uniform $d=5$", "lange_d7": "Uniform $d=7$", "nvidia_d5": "NVIDIA $d=5$"}
sl = {"w2": "all pairs", "w3_known": "first 594 known triples", "w3_random": "1,998,992 random triples"}
L = [r"\begin{tabular}{lllrrrrrr}", r"\toprule",
     r" & & & \multicolumn{2}{c}{not covered} & \multicolumn{4}{c}{failures} \\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
     r"Model & Sets & Decoder & edge & fault & plain & edge trig. & fault trig. & table \\", r"\midrule"]
for c in ("lange_d5", "lange_d7", "nvidia_d5"):
    for s in ("w2", "w3_known", "w3_random"):
        if s not in R[c]:
            continue
        x = R[c][s]
        for k in [k[5:] for k in x if k.startswith("fail_")]:
            f = x["fail_" + k]
            pl = plain.get((c, s, k), "--")
            L.append(f"{lab[c]} & {sl[s]} & {k} & {x['n']-x['fireA']:,} & {x['n']-x['fireC']:,} & {pl:,} & "
                     f"{f['guardA']} & {f['guardC']} & 0 \\\\" if pl != "--" else
                     f"{lab[c]} & {sl[s]} & {k} & {x['n']-x['fireA']:,} & {x['n']-x['fireC']:,} & -- & "
                     f"{f['guardA']} & {f['guardC']} & 0 \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/mwpm_guard_table.tex", "w").write("\n".join(L).replace(",", "{,}") + "\n")
print("\n".join(L))
