"""v19 (reviewer B, Q3): is any failing pair of DEM mechanisms a single physical event?
For each failing pair of Lange's GNN (d=5: 27, d=7: 8, uniform model, p=1e-3 circuit) we ask Stim which
physical error terms (instruction, targets, Pauli term) produce each mechanism of the undecomposed DEM
(explain_detector_error_model_errors, reduce_to_one_representative_error=False). A pair is "one physical
event" only if a single physical error term produces the union of both mechanisms' effects, i.e. if some term
explains mechanism a and mechanism b at once. With decompose_errors=False every physical Pauli term maps to
exactly ONE mechanism (Stim merges terms with identical effects), so we also report whether the two mechanisms
share a source channel (same gate/qubits/tick), in which case they are mutually exclusive terms of one channel.
Output: results/pair_physical_sources.json"""
import json, sys
from pathlib import Path
import stim
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import surface_code_circuit, fault_model  # noqa: E402

fa = json.load(open(ROOT / "results/failing_sets_analysis.json"))
out = {}
for d, key in ((5, "lange_d5_pairs"), (7, "lange_d7_pairs")):
    circ = surface_code_circuit(d, 1e-3)
    dem = circ.detector_error_model(decompose_errors=False).flattened()
    errs = [inst for inst in dem if inst.type == "error"]
    fm = fault_model(circ)
    assert len(errs) == len(fm.p)
    pairs = [tuple(r["faults"]) for r in fa[key]["rows"]]
    need = sorted({f for pr in pairs for f in pr})
    filt = stim.DetectorErrorModel()
    for f in need:
        filt.append(errs[f])
    expl = circ.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=False)
    def k(targets):
        return tuple(sorted(str(t) for t in targets))
    src = {}
    for e in expl:
        locs = set()
        for loc in e.circuit_error_locations:
            ch = (loc.tick_offset, loc.instruction_targets.gate, tuple(str(t) for t in loc.instruction_targets.targets_in_range))
            locs.add(ch)
        src[k([t.dem_target for t in e.dem_error_terms])] = locs
    m = {f: src[k(errs[f].targets_copy())] for f in need}
    rows = []
    for a, b in pairs:
        shared = m[a] & m[b]
        rows.append({"pair": [a, b], "n_terms_a": len(m[a]), "n_terms_b": len(m[b]), "shared_channels": len(shared)})
    out[f"d{d}"] = {"n_pairs": len(pairs), "pairs_sharing_a_channel": sum(r["shared_channels"] > 0 for r in rows),
                    "note": "decompose_errors=False: each physical Pauli term maps to one mechanism, so no single "
                            "physical term produces a failing pair; shared channel = two mutually exclusive terms of one channel",
                    "rows": rows}
    print(d, out[f"d{d}"]["n_pairs"], out[f"d{d}"]["pairs_sharing_a_channel"], flush=True)
json.dump(out, open(ROOT / "results/pair_physical_sources.json", "w"), indent=1)
