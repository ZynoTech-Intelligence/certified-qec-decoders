"""v20 (review 24, panel C): ONE bootstrap for every d=7 payoff row, including the triple-stage models
trip_s0/trip_s1 (complete per-set flag files, every chunk checked by complete()), with paired tests
trip_sX - sX and a per-stratum split of the point difference sX+G3 - released+G3. Output:
results/payoff_onesource_v20.json. Copy of 64 otherwise:

v19: released network + Guard3 next to pair-certified + Guard3, same method as 53 (stratified part only).
Output: results/released_guard_paired.json. Copy of 53 part (1) with the tag "released" (per-set flags from
49 --stage model --tag released; exact pair term from cert_lange_d7.json) and paired comparisons
sX+G3 vs released+G3 and released+G3 vs released. The bootstrap is redrawn, so the shared rows can differ from
phase4_stats.json in the last digit.

Original 53 docstring:

(1) d=7 stratified simulation, per-set flags from 49_strat_flags.py (same 7.28e7 fault sets for every decoder):
    * every network X alone and X + Guard3 (guard answer when the guard answers, X otherwise): LER/MWPM ratio
      at p = 1.5, 2, 3e-4 with a paired bootstrap (per stratum, one multinomial draw of the joint per-set outcome
      pattern of all decoders involved, same random numbers for all p, 4000 draws), as in 31c_crossover_ci.py.
      Exact w <= 2 terms from the certificates (Guard3: 0 by Theorem 1).
    * paired comparisons A vs B: ratio difference R_A - R_B with paired-bootstrap 95% interval and the fraction of
      draws with R_A < R_B; at w = 3 the exact two-sided McNemar test on the sampled triples (sets where exactly one
      of A, B fails).
    * Guard3 check: number of sampled sets with w <= 3 on which the guarded decoder fails (Theorem 1: 0).
(2) Training arms (results/certtrain_summary.json from 45): Fisher exact test of certified seeds between arms;
    Holm correction of the per-seed held-out McNemar tests within each arm (4 p x seeds).
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402

P_LIST = [1.5e-4, 2e-4, 3e-4]
TARGET = {3: 30_000_000, 4: 30_000_000, 5: 8_000_000, 6: 3_000_000, 7: 1_000_000, 8: 400_000, 9: 200_000, 10: 200_000}
CHUNK = 200_000
NB = 4000
FL = ROOT / "results/strat_flags"
chunks = [(w, k) for k in range(150) for w, t in TARGET.items() if k < max(1, t // CHUNK)]
out = {}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def fisher_two_sided(a, b, c, d):
    """2x2 table [[a, b], [c, d]]; two-sided exact p (sum of tables with prob <= observed)."""
    r1, c1, n = a + b, a + c, a + b + c + d
    def pr(x):
        return comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, r1 + c1 - n), min(r1, c1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


# ---------------- (1) stratified flags ----------------

C = dict(np.load(FL / "common.npz"))
def complete(t):
    """Use a per-network flag file only if every chunk is present. The 'checked' flag of 49 is NOT required:
    49 ran the network on CPU, 44 on CUDA, so per-stratum GNN counts differ slightly (logits near 0 flip);
    all decoders here are compared on the flags of the same file, i.e. on identical sets."""
    f = FL / f"{t}.npz"
    if not f.exists():
        return False
    keys = set(np.load(f).files)
    return all(f"gnn_{w}_{k}" in keys and f"gnn_wt_{w}_{k}" in keys for (w, k) in chunks)


tags = [t for t in ("released", "s0", "s1", "s2", "trip_s0", "trip_s1") if complete(t)]
assert "released" in tags, tags
print("complete flag files:", tags, flush=True)
M = {t: dict(np.load(FL / f"{t}.npz")) for t in tags}


def pairs_of(tag):
    if tag == "released":
        return [tuple(x) for x in json.load(open(ROOT / "results/cert_lange_d7.json"))["plain"]["examples"]["2"]]
    if tag.startswith("trip_"):
        pc = json.load(open(ROOT / f"results/triptrain/d7_{tag[5:]}/log.json"))["pair_certs"][-1]
        assert pc["fail_w1"] == 0 and len(pc["sets"]) == pc["fail_w2"]
        return [x for x in pc["sets"] if len(x) == 2]
    arm = "plain" if tag.startswith("plain_") else "certified"
    last = json.load(open(ROOT / f"results/certtrain/d7_{arm}_{tag.split('_')[-1]}/log.json"))["rounds"][-1]
    assert last["cert_fail_w1"] == 0 and len(last.get("cert_sets", [])) == last["cert_fail_w2"]
    return [x for x in last.get("cert_sets", []) if len(x) == 2]


# exact w<=2 term per p for each decoder
PW, R2E = {}, {}
for p in P_LIST:
    pr = fault_model(surface_code_circuit(7, p)).p
    r = pr / (1 - pr)
    P = np.zeros(len(pr) + 1); P[0] = 1.0
    for i, x in enumerate(pr):
        P[1:i + 2] = P[1:i + 2] * (1 - x) + P[:i + 1] * x
        P[0] *= 1 - x
    E = np.zeros(3); E[0] = 1
    for x in r:
        E[1:] = E[1:] + x * E[:-1]
    PW[p] = P; R2E[p] = (r, E[2])
st0 = json.load(open(ROOT / "results/stratified_d7.json"))


def exact2(dec):
    """w<=2 term of LER for decoder name at each p."""
    out_ = []
    for p in P_LIST:
        r, e2 = R2E[p]
        if dec.startswith("MWPM"):
            sets = st0["exact12"][str(p)]["mwpm_w2_fail_sets"]
        elif dec.endswith("+G3"):
            sets = []
        else:
            sets = pairs_of(dec)
        out_.append(PW[p][2] * sum(r[a] * r[b] for a, b in sets) / e2)
    return np.array(out_)


def fails(dec, key):
    """(indices, weights (n,3)) of failing sets of decoder dec in chunk key."""
    if dec.startswith("MWPM"):
        i = int(dec[4])
        return C[f"mwpm{i}_{key}"], C[f"mwpm{i}_wt_{key}"]
    base = dec[:-3] if dec.endswith("+G3") else dec
    idx, W = M[base][f"gnn_{key}"], M[base][f"gnn_wt_{key}"]
    if dec.endswith("+G3"):
        ans = np.unpackbits(C[f"ans_{key}"])[:CHUNK].astype(bool)
        keep = ~ans[idx]
        gi, gw = C[f"gwrong_{key}"], C[f"gwrong_wt_{key}"]
        idx = np.concatenate([idx[keep], gi]); W = np.concatenate([W[keep], gw])
        o = np.argsort(idx); idx, W = idx[o], W[o]
    return idx, W


def joint(decs):
    """Per stratum: patterns (bitmask over decs) -> weighted mass per p, plus n and sw."""
    S = {}
    for w in TARGET:
        acc = {}; n = 0; sw = np.zeros(3); w3fail = {d: 0 for d in decs}
        for (ww, k) in chunks:
            if ww != w:
                continue
            key = f"{w}_{k}"
            n += CHUNK; sw += C[f"sw_{key}"]
            per = [fails(d, key) for d in decs]
            u = np.unique(np.concatenate([x[0] for x in per])) if per else np.array([], int)
            mask = np.zeros(len(u), np.int64); Wu = np.zeros((len(u), 3))
            for j, (idx, W) in enumerate(per):
                pos = np.searchsorted(u, idx)
                mask[pos] |= 1 << j
                Wu[pos] = W
                w3fail[decs[j]] += len(idx)
            # weights for sets where only MWPM fails at some p but not others are handled by W per decoder;
            # for simplicity patterns use the union weight (all per-p weights agree within 1e-3).
            for mk in np.unique(mask):
                sel = mask == mk
                acc[int(mk)] = acc.get(int(mk), np.zeros(3)) + Wu[sel].sum(0)
        S[w] = {"n": n, "sw": sw, "pat": acc, "nfail": w3fail}
    return S


def boot(decs, num, den):
    """num/den: lists of decoder names (sum of LER over them not used; single decoder each). Returns point and draws."""
    S = joint(decs)
    pts = {d: exact2(d).copy() for d in decs}
    bs = {d: np.tile(exact2(d), (NB, 1)) for d in decs}
    for w, s in S.items():
        pats = sorted(s["pat"])
        frac = np.array([[s["pat"][m][pi] / s["sw"][pi] for m in pats] for pi in range(3)])  # (3, K)
        rng = np.random.default_rng([53, w])
        base = frac[1] if len(pats) else np.zeros(0)
        probs = np.append(base, max(0.0, 1 - base.sum()))
        dr = rng.multinomial(s["n"], probs, size=NB)[:, :-1] / s["n"]          # (NB, K) at p0 fractions
        scale = np.where(base > 0, frac / np.where(base > 0, base, 1), 0)       # per-p reweight of each pattern
        for j, d in enumerate(decs):
            sel = np.array([(m >> j) & 1 for m in pats], bool)
            for pi in range(3):
                pts[d][pi] += PW[P_LIST[pi]][w] * frac[pi][sel].sum()
                bs[d][:, pi] += PW[P_LIST[pi]][w] * (dr[:, sel] * scale[pi][sel]).sum(1)
    return S, pts, bs


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


res = {"tags": tags}
MW = ["MWPM0", "MWPM1", "MWPM2"]
decs_all = MW + tags + [t + "+G3" for t in tags]
S, pts, bs = boot(decs_all, None, None)
res["ratio"] = {}
mwp = np.stack([pts[m][i] for i, m in enumerate(MW)])
mwb = np.stack([bs[m][:, i] for i, m in enumerate(MW)], 1)
for d in decs_all[3:]:
    R = pts[d] / mwp; B = bs[d] / mwb
    res["ratio"][d] = {f"{p:g}": {"point": float(R[i]), "ci": ci(B[:, i]), "frac_below_1": float((B[:, i] < 1).mean())}
                       for i, p in enumerate(P_LIST)}
    res["ratio"][d]["ler"] = {f"{p:g}": float(pts[d][i]) for i, p in enumerate(P_LIST)}
res["mwpm_ler"] = {f"{p:g}": float(mwp[i]) for i, p in enumerate(P_LIST)}
res["sampled_fails_w3"] = {d: S[3]["nfail"][d] for d in decs_all}
res["sampled_fails_w4"] = {d: S[4]["nfail"][d] for d in decs_all}
res["guard_wrong_w3_sets"] = int(sum(len(C[f"gwrong_3_{k}"]) for (w, k) in chunks if w == 3))
res["guard_wrong_w4_sets"] = int(sum(len(C[f"gwrong_4_{k}"]) for (w, k) in chunks if w == 4))
res["guard_answered"] = {str(w): int(sum(np.unpackbits(C[f"ans_{w}_{k}"])[:CHUNK].sum() for (ww, k) in chunks if ww == w))
                         for w in TARGET}
# paired comparisons
comp = {}
pairs_cmp = [(a + "+G3", "released+G3") for a in tags if a.startswith("s")]
pairs_cmp += [(t, t[5:]) for t in tags if t.startswith("trip_")]
pairs_cmp += [("released+G3", "released")] + [(a, "released") for a in tags if a.startswith("s")]
for a, b in pairs_cmp:
    D_ = bs[a] / mwb - bs[b] / mwb
    pt = pts[a] / mwp - pts[b] / mwp
    na = nb = 0
    for (w, k) in chunks:
        if w != 3:
            continue
        ia = set(fails(a, f"3_{k}")[0].tolist()); ib = set(fails(b, f"3_{k}")[0].tolist())
        na += len(ia - ib); nb += len(ib - ia)
    comp[f"{a} - {b}"] = {f"{p:g}": {"diff": float(pt[i]), "ci": ci(D_[:, i]), "frac_a_better": float((D_[:, i] < 0).mean())}
                          for i, p in enumerate(P_LIST)}
    comp[f"{a} - {b}"]["w3_only_a"] = na; comp[f"{a} - {b}"]["w3_only_b"] = nb
    comp[f"{a} - {b}"]["w3_mcnemar_p"] = mcnemar(na, nb)
res["paired"] = comp
# per-stratum split of point differences (contribution of stratum w to R_a - R_b)
split = {}
for a, b in pairs_cmp:
    if not a.endswith("+G3") and not a.startswith("trip_"):
        continue
    ia, ib = decs_all.index(a), decs_all.index(b)
    e = {"w<=2": [float(x) for x in (exact2(a) - exact2(b)) / mwp]}
    for w, s_ in S.items():
        c = np.zeros(3)
        for m, v in s_["pat"].items():
            c += (((m >> ia) & 1) - ((m >> ib) & 1)) * v / s_["sw"] * np.array([PW[p][w] for p in P_LIST])
        e[str(w)] = (c / mwp).tolist()
    e["nfail_a"] = {str(w): S[w]["nfail"][a] for w in S}; e["nfail_b"] = {str(w): S[w]["nfail"][b] for w in S}
    split[f"{a} - {b}"] = e
res["per_stratum_split"] = split
res["complete_tags"] = tags
json.dump(res, open(ROOT / "results/payoff_onesource_v20.json", "w"), indent=1)
print(json.dumps(res, indent=1)[:6000])
