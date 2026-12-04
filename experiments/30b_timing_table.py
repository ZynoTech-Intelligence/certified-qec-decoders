"""Writes draft/shared/timing_table.tex from results/timing.json (script 30)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = json.load(open(ROOT / "results/timing.json"))


def us(x):
    return f"{x:,.1f}" if x < 100 else f"{x:,.0f}"


rows = [("Guard lookup (Python dict)", "guard_lookup"),
        ("PyMatching, one shot", "mwpm_b1"), ("PyMatching, batch 1024", "mwpm_b1024"),
        ("GNN, CPU, batch 1", "gnn_cpu_b1"), ("GNN, CPU, batch 1024", "gnn_cpu_b1024"),
        ("GNN, GPU, batch 1", "gnn_cuda_b1"), ("GNN, GPU, batch 1024", "gnn_cuda_b1024"),
        ("GNN, GPU, batch 1024, batched $k$-NN", "gnnfast_cuda_b1024")]
L = [r"\begin{tabular}{lrrrr}", r"\toprule",
     r" & \multicolumn{2}{c}{$d=5$} & \multicolumn{2}{c}{$d=7$} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r"Per syndrome ($\mu$s) & median & 99th pct. & median & 99th pct. \\", r"\midrule"]
for name, k in rows:
    a, b = T["d5"][k], T["d7"][k]
    L.append(f"{name} & {us(a['median_us'])} & {us(a['p99_us'])} & {us(b['median_us'])} & {us(b['p99_us'])} \\\\")
L += [r"\midrule",
      f"Table entries & \\multicolumn{{2}}{{r}}{{{T['d5']['table_entries']:,}}} & \\multicolumn{{2}}{{r}}{{{T['d7']['table_entries']:,}}} \\\\",
      f"Table memory (GB, process RSS) & \\multicolumn{{2}}{{r}}{{{T['d5']['table_rss_bytes']/1e9:.2f}}} & \\multicolumn{{2}}{{r}}{{{T['d7']['table_rss_bytes']/1e9:.2f}}} \\\\",
      f"Table build time (s) & \\multicolumn{{2}}{{r}}{{{T['d5']['table_build_s']:.1f}}} & \\multicolumn{{2}}{{r}}{{{T['d7']['table_build_s']:.1f}}} \\\\",
      r"\bottomrule", r"\end{tabular}"]
open(ROOT.parent / "draft/shared/timing_table.tex", "w").write("\n".join(L).replace(",", "{,}") + "\n")
print("\n".join(L))
