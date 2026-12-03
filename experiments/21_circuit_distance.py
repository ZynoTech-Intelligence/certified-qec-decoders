"""Circuit-level fault distance of the Stim circuits used for Lange's decoders (d = 3, 5, 7).
Stim's graphlike search and its bounded search over undetectable logical errors."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import surface_code_circuit  # noqa: E402

out = {}
for d in (3, 5, 7):
    c = surface_code_circuit(d, 1e-3)
    g = len(c.shortest_graphlike_error())
    u = len(c.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=4, dont_explore_edges_with_degree_above=9999,
        dont_explore_edges_increasing_symptom_degree=False, canonicalize_circuit_errors=True))
    out[d] = {"graphlike": g, "undetectable_search": u}
    print(f"d={d}: shortest graphlike logical error {g}, bounded undetectable search {u}")
json.dump(out, open(ROOT / "results/circuit_distance.json", "w"), indent=1)
