"""v19 (reviewer C): Chao2 estimate of the number of failing triples of the released d=7 GNN with Chao's
log-normal 95% interval. Inputs (from the triple search, triples_lange_d7_all.json / paper): m=10 annealing runs,
1,132 distinct failing triples, 3 of them found in exactly two runs (Q2=3), the rest once (Q1=1,129).
Output: results/triple_chao2_ci.json"""
import json, math
from pathlib import Path
S, Q2, m = 1132, 3, 10
Q1 = S - Q2; A = (m - 1) / m; r = Q1 / Q2
N = S + A * Q1 ** 2 / (2 * Q2); T = N - S
v = Q2 * (A / 2 * r ** 2 + A ** 2 * r ** 3 + A ** 2 / 4 * r ** 4)
K = math.exp(1.96 * math.sqrt(math.log(1 + v / T ** 2)))
lo, hi = S + T / K, S + T * K
out = {"S_obs": S, "Q1": Q1, "Q2": Q2, "m": m, "chao2": N, "ci95": [lo, hi],
       "seen_fraction": S / N, "seen_fraction_ci95": [S / hi, S / lo]}
print(out)
json.dump(out, open(Path(__file__).resolve().parents[1] / "results/triple_chao2_ci.json", "w"), indent=1)
