"""Paired exact test on the sampled w=3 stratum of the d=7 direct simulation (phase 4).
Every network was run on the SAME 3e7 sampled triples (31/44 draw them with rng [31, 3, k]); the JSONs store
every failing triple (found_gnn). Two-sided exact McNemar on the discordant triples (fails for one network only).
Output: results/triple_mcnemar.json
"""
import json
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def trip(f):
    return {tuple(x) for x in json.load(open(ROOT / f))["strata"]["3"]["found_gnn"]}


F = {"released": "results/stratified_d7.json"}
F.update({f"s{s}": f"results/stratified_d7_cert_s{s}.json" for s in range(3)})
F.update({f"trip_s{s}": f"results/stratified_d7_cert_trip_s{s}.json" for s in range(2)})
T = {k: trip(v) for k, v in F.items()}
out = {"n_fail": {k: len(v) for k, v in T.items()}, "tests": {}}
for a, b in [("trip_s0", "s0"), ("trip_s1", "s1"), ("s0", "released"), ("s1", "released"), ("s2", "released"),
             ("trip_s0", "released"), ("trip_s1", "released")]:
    oa, ob = len(T[a] - T[b]), len(T[b] - T[a])
    out["tests"][f"{a} vs {b}"] = {"only_a": oa, "only_b": ob, "both": len(T[a] & T[b]), "mcnemar_p": mcnemar(oa, ob)}
# pooled: both triple-stage seeds vs their pair-certified starting points
oa = sum(out["tests"][f"trip_s{s} vs s{s}"]["only_a"] for s in range(2))
ob = sum(out["tests"][f"trip_s{s} vs s{s}"]["only_b"] for s in range(2))
out["tests"]["pooled trip vs pair-certified (s0, s1)"] = {"only_a": oa, "only_b": ob, "mcnemar_p": mcnemar(oa, ob)}
json.dump(out, open(ROOT / "results/triple_mcnemar.json", "w"), indent=1)
print(json.dumps(out, indent=1))
