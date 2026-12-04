"""Fig 7 (new): anatomy of the 35 certified failing pairs of Lange's GNN (27 at d=5, 8 at d=7).

Pairs: results/floor_lange_d{5,7}.json (identical to the full certified lists; counts checked against
results/cert_lange_d{5,7}.json). Fault footprints from the Stim fault model (qecrobust.dem); network logits
recomputed with qecrobust.lange.LangeDecoder and the published weights. No numbers are typed in."""
import collections
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figv3_style import DEC, FULL, INK, MUTED, ROOT, panel, save

sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

CATS = [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1), (4, 2)]  # (detectors fired, rounds spanned)
CLAB = ["1 det.", "2 det., 1 round", "2 det., 2 rounds", "3 det., 1 round", "3 det., 2 rounds",
        "4 det., 1 round", "4 det., 2 rounds"]
info = {}
for d in (5, 7):
    c = surface_code_circuit(d, 0.004); fm = fault_model(c)
    co = np.array(list(c.get_detector_coordinates().values()))
    pairs = json.load(open(ROOT / f"results/floor_lange_d{d}.json"))["pairs"]
    cert = json.load(open(ROOT / f"results/cert_lange_d{d}.json"))
    assert len(pairs) == cert["plain"]["failures"]["2"]

    def cat(f):
        ds = np.flatnonzero(fm.H[:, f]); return (len(ds), len(set(co[ds, 2])))
    allc = collections.Counter(cat(f) for f in range(fm.num_faults))
    fs = sorted({f for p in pairs for f in p})
    pc = collections.Counter(cat(f) for f in fs)
    S = np.array([fm.syndrome(p) for p in pairs])
    truth = np.array([int(fm.logical(p)[0]) for p in pairs])
    net = LangeDecoder(str(ROOT / f"external/lange_models/d{d}_d_t_{d}.pt"), d, d)
    logit = net.logits_numpy(S)[:, 0]
    assert np.all((logit > 0) != truth.astype(bool)), "every certified pair must be a failure"
    share = np.array([bool(set(np.flatnonzero(fm.H[:, a])) & set(np.flatnonzero(fm.H[:, b]))) for a, b in pairs])
    info[d] = dict(all=np.array([allc[k] for k in CATS]) / fm.num_faults, nall=fm.num_faults,
                   pair=np.array([pc[k] for k in CATS]) / len(fs), npair=len(fs),
                   truth=truth, logit=logit, share=share, n=len(pairs))
    print(d, "faults", len(fs), "of", fm.num_faults, dict(pc), "share", share.sum(), "truth1", truth.sum(),
          "logit range", logit.min(), logit.max())

fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.75), layout="constrained",
                        gridspec_kw=dict(width_ratios=[1.45, 1.0, 1.0]))
# (a) footprint of the faults that appear in failing pairs vs all faults
ax = axs[0]
y = np.arange(len(CATS))[::-1]
h = 0.2
for k, (lab, vals, col, hatch) in enumerate([
        ("all, d = 5", info[5]["all"], "#C9CDD4", None),
        (f"in failing pairs, d = 5", info[5]["pair"], DEC["Lange"], None),
        ("all, d = 7", info[7]["all"], "#E6E8EC", None),
        (f"in failing pairs, d = 7", info[7]["pair"], "#9C4A1C", None)]):
    ax.barh(y + (1.5 - k) * h, 100 * vals, h * 0.92, color=col, label=lab, zorder=2)
ax.set_yticks(y); ax.set_yticklabels(CLAB)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("share of faults (%)"); ax.set_xlim(0, 62)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=7.2, handlelength=1.0, handleheight=0.8,
          columnspacing=0.8, borderaxespad=0.1)

# (b) pair structure
ax = axs[1]
rows = [("true 0, net 1", lambda I: (I["truth"] == 0).sum()), ("true 1, net 0", lambda I: (I["truth"] == 1).sum()),
        ("share a detector", lambda I: I["share"].sum()), ("disjoint", lambda I: (~I["share"]).sum())]
yy = np.array([3.3, 2.7, 1.3, 0.7])
for k, (d, col) in enumerate([(5, DEC["Lange"]), (7, "#9C4A1C")]):
    v = np.array([f(info[d]) for _, f in rows])
    ax.barh(yy + (0.13 if k == 0 else -0.13), v, 0.24, color=col, zorder=2, label=f"d = {d} ({info[d]['n']} pairs)")
    for yv, vv in zip(yy + (0.13 if k == 0 else -0.13), v):
        ax.text(vv + 0.4, yv, str(vv), va="center", fontsize=7, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows]); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 31); ax.set_xlabel("failing pairs"); ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=7.2, handlelength=1.0, borderaxespad=0.1)
ax.set_ylim(0.2, 3.8)

# (c) network confidence on its wrong answers
ax = axs[2]
rng = np.random.default_rng(0)
for k, d in enumerate((5, 7)):
    I = info[d]
    for tval, mk in ((0, "o"), (1, "s")):
        sel = I["truth"] == tval
        if sel.any():
            ax.plot(k + rng.uniform(-0.17, 0.17, sel.sum()), I["logit"][sel], mk, ls="none", ms=4,
                    mfc=DEC["Lange"] if d == 5 else "#9C4A1C", mec="white", mew=0.4, alpha=0.95, zorder=3)
ax.axhline(0, color=INK, lw=0.7)
ax.text(1.48, -0.1, "threshold", ha="right", va="top", fontsize=7.2, color=MUTED)
ax.set_xticks([0, 1]); ax.set_xticklabels(["d = 5", "d = 7"]); ax.set_xlim(-0.5, 1.5)
ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False)
ax.set_ylabel("network logit (> 0 means flip)")
ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, mfc="#777", mec="white", label="true answer 0"),
                   Line2D([], [], ls="none", marker="s", ms=4, mfc="#777", mec="white", label="true answer 1")],
          loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=7.2, handletextpad=0.2, borderaxespad=0.1)
for a_, l, x in zip(axs, "abc", (-0.55, -0.62, -0.32)):
    a_.text(x, 1.0, f"({l})", transform=a_.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
save(fig, "fig7_failure_anatomy")
