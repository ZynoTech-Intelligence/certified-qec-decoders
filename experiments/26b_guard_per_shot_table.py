"""Writes draft/shared/guard_per_shot_table.tex from results/guard_per_shot.json (script 26)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results/guard_per_shot.json"))


def c(n):
    return f"{n:,}".replace(",", "{,}")


def pp(p):
    m = round(p * 1e3)
    return r"$10^{-3}$" if m == 1 else rf"${m}\times10^{{-3}}$"


L = [r"\begin{tabular}{rlrrrrrr}", r"\toprule",
     r"$d$ & guard & $p$ & shots & answered by lookup & GNN fails & guarded fails & changed (broke) \\", r"\midrule"]
tot = {"shots": 0, "guard_answered": 0, "changed": 0, "changed_broke": 0}
for k, x in R.items():
    g = "$t=2$" if x["d"] == 5 else "$t=3$"
    L.append(f"{x['d']} & {g} & {pp(x['p'])} & {c(x['shots'])} & {c(x['guard_answered'])} & {c(x['net_fail'])} & "
             f"{c(x['guard_fail'])} & {x['changed']} ({x['changed_broke']}) \\\\")
    for t in tot:
        tot[t] += x[t]
L += [r"\midrule", f"\\multicolumn{{3}}{{l}}{{total}} & {c(tot['shots'])} & {c(tot['guard_answered'])} & & & "
      f"{tot['changed']} ({tot['changed_broke']}) \\\\", r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/guard_per_shot_table.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
