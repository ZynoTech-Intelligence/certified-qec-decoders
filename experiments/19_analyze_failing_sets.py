"""Cheap analysis of the failing fault sets already found (no new search).

For every certified failing pair of Lange's GNN (d=5: 27, d=7: 8), every failing pair of the
NVIDIA decoders (d=5 and d=7) and the 594 failing triples at d=7, record:
  * per fault: number of detectors it flips, whether it flips the logical, its type
    (boundary: 1 detector; time-like: 2 detectors, same (x,y); space-like: 2 detectors,
    same round; space-time: 2 detectors, different (x,y) and round; >2 detectors: multi),
    and its prior relative to p;
  * per set: syndrome weight, rounds touched, whether the two faults share a detector,
    true logical flip, decoder output, network logit (Lange), MWPM output.
Output: results/failing_sets_analysis.json and a printed summary.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402


def ftype(fm, co, j):
    dets = np.flatnonzero(fm.H[:, j])
    if len(dets) == 0:
        return "none"
    if len(dets) == 1:
        return "boundary"
    if len(dets) > 2:
        return "multi"
    a, b = co[dets[0]], co[dets[1]]
    if len(a) < 3 or len(b) < 3:
        return "two-detector"  # circuit without detector coordinates (NVIDIA)
    if a[0] == b[0] and a[1] == b[1]:
        return "time-like"
    if a[2] == b[2]:
        return "space-like"
    return "space-time"


def analyse(fm, co, sets, dec_logits, mwpm, p_ref, n_rounds):
    sets = [tuple(map(int, s)) for s in sets]
    Ht, Lt = fm.H.T.astype(np.uint8), fm.L.T.astype(np.uint8)
    idx = np.array(sets)
    S = np.bitwise_xor.reduce(Ht[idx], 1).astype(bool)
    Y = np.bitwise_xor.reduce(Lt[idx], 1).astype(bool)[:, 0]
    z = dec_logits(S) if dec_logits else None
    m = mwpm.decode_batch(S).astype(bool)[:, 0]
    rows = []
    for k, s in enumerate(sets):
        dsets = [set(np.flatnonzero(fm.H[:, j])) for j in s]
        fired = np.flatnonzero(S[k])
        rounds = sorted({int(co[i][2]) for i in fired if len(co[i]) > 2})
        rows.append({
            "faults": list(s),
            "types": [ftype(fm, co, j) for j in s],
            "n_det": [len(x) for x in dsets],
            "flips_L": [int(fm.L[0, j]) for j in s],
            "prior_over_p": [round(float(fm.p[j] / p_ref), 4) for j in s],
            "share_detector": bool(any(dsets[i] & dsets[j] for i in range(len(dsets)) for j in range(i + 1, len(dsets)))),
            "syndrome_weight": int(len(fired)),
            "rounds": rounds,
            "touches_time_boundary": bool(rounds and (rounds[0] == 0 or rounds[-1] == n_rounds)),
            "true_flip": int(Y[k]),
            "logit": None if z is None else float(z[k, 0]),
            "mwpm_correct": bool(m[k] == Y[k]),
        })
    return rows


def summary(name, rows):
    c = Counter(tuple(sorted(r["types"])) for r in rows)
    out = {
        "n": len(rows),
        "true_no_flip": sum(r["true_flip"] == 0 for r in rows),
        "share_detector": sum(r["share_detector"] for r in rows),
        "mwpm_correct": sum(r["mwpm_correct"] for r in rows),
        "touches_time_boundary": sum(r["touches_time_boundary"] for r in rows),
        "syndrome_weight": dict(sorted(Counter(r["syndrome_weight"] for r in rows).items())),
        "type_combos": {" + ".join(k): v for k, v in c.most_common()},
        "distinct_faults": len({f for r in rows for f in r["faults"]}),
        "max_fault_multiplicity": max(Counter(f for r in rows for f in r["faults"]).values()),
    }
    if rows and rows[0]["logit"] is not None:
        lg = np.array([abs(r["logit"]) for r in rows])
        out["abs_logit_median"] = float(np.median(lg))
        out["abs_logit_max"] = float(lg.max())
    print(f"== {name}: {json.dumps(out)}", flush=True)
    return out


res = {}
dev = "cuda" if torch.cuda.is_available() else "cpu"
for d in (5, 7):
    p = 0.004
    c = surface_code_circuit(d, p)
    fm = fault_model(c)
    co = c.get_detector_coordinates()
    # MWPM with the p = 1e-3 weights, the same matcher as the certificate and the spectrum
    c1 = surface_code_circuit(d, 0.001)
    mw = pymatching.Matching.from_detector_error_model(c1.detector_error_model(decompose_errors=True))
    dec = LangeDecoder(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt", d, d, dev)
    pairs = json.load(open(ROOT / f"results/floor_lange_d{d}.json"))["pairs"]
    rows = analyse(fm, co, pairs, dec.logits_numpy, mw, p, d)
    res[f"lange_d{d}_pairs"] = {"summary": summary(f"Lange d={d} pairs", rows), "rows": rows}
    all_types = Counter(ftype(fm, co, j) for j in range(fm.num_faults))
    res[f"lange_d{d}_all_fault_types"] = dict(all_types)
    print(f"   all faults d={d}: {dict(all_types)}")
    if d == 7:
        tri = json.load(open(ROOT / "results/triples_lange_d7.json"))
        rows = analyse(fm, co, tri, dec.logits_numpy, mw, p, d)
        s = summary("Lange d=7 triples", rows)
        s["mwpm_correct_note"] = "MWPM must be correct on all (t=3)"
        res["lange_d7_triples"] = {"summary": s}
    del dec
    torch.cuda.empty_cache()

try:
    from qecrobust.nvidia import NvidiaDecoder, nvidia_fault_model
    for d, fname in [(5, "nvidia_d5_pairs.json"), (7, "nvidia_d7_pairs.json")]:
        p = 0.003
        nd = NvidiaDecoder(d, p, model="fast")
        fm = nvidia_fault_model(nd.circuit)
        co = nd.circuit.get_detector_coordinates()
        nr = d
        bad = json.load(open(ROOT / "results" / fname))
        for name in ("PyMatching", "Fast", "Accurate"):
            if not bad.get(name):
                continue
            rows = analyse(fm, co, bad[name], None, nd.matcher, p, nr)
            res[f"nvidia_d{d}_{name}"] = {"summary": summary(f"NVIDIA d={d} {name}", rows), "rows": rows if d == 7 else None}
        res[f"nvidia_d{d}_all_fault_types"] = dict(Counter(ftype(fm, co, j) for j in range(fm.num_faults)))
        print(f"   all faults NVIDIA d={d}: {res[f'nvidia_d{d}_all_fault_types']}")
        del nd
        torch.cuda.empty_cache()
except Exception as ex:  # NVIDIA assets optional
    print("NVIDIA part skipped:", repr(ex))

json.dump(res, open(ROOT / "results/failing_sets_analysis.json", "w"), indent=1)
