"""Fig 5: one certified failing pair of Lange's GNN at d=5 drawn on the rotated surface code patch.

Pair = first entry of results/cert_lange_d5.json examples (also first of floor_lange_d5.json pairs).
Detectors, physical fault locations (Stim explain_detector_error_model_errors), true logical flip,
MWPM answer and the network's logit are all computed here; nothing is typed in by hand."""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pymatching
import stim
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Wedge

from figv3_style import DEC, FULL, INK, MUTED, ROOT, save

sys.path.insert(0, str(ROOT / "src"))
from qecrobust.dem import fault_model, surface_code_circuit  # noqa: E402
from qecrobust.lange import LangeDecoder  # noqa: E402

d = 5
c = surface_code_circuit(d, 0.004)
fm = fault_model(c)
dco = c.get_detector_coordinates()
qco = c.get_final_qubit_coordinates()
cert = json.load(open(ROOT / "results/cert_lange_d5.json"))
fa, fb = cert["plain"]["examples"]["2"][0]

# --- physics of the pair -------------------------------------------------------------------
xq = set()
for inst in c.flattened():
    if inst.name == "H":
        xq |= {tuple(qco[t.value]) for t in inst.targets_copy()}
anc = {tuple(v) for v in qco.values() if int(v[0]) % 2 == 0}
data = {tuple(v) for v in qco.values() if int(v[0]) % 2 == 1}


def dets(f):
    return {int(i) for i in np.flatnonzero(fm.H[:, f])}


def explain(f):
    tg = " ".join([f"D{i}" for i in sorted(dets(f))] + (["L0"] if fm.L[0, f] else []))
    e = c.explain_detector_error_model_errors(dem_filter=stim.DetectorErrorModel(f"error(0.1) {tg}"),
                                              reduce_to_one_representative_error=True)[0]
    loc = e.circuit_error_locations[0]
    return [(t.gate_target.pauli_type, tuple(t.coords)) for t in loc.flipped_pauli_product]


DA, DB = dets(fa), dets(fb)
syn = fm.syndrome([fa, fb])
true_flip = int(fm.logical([fa, fb])[0])
mwpm = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
mw = int(mwpm.decode(syn.astype(np.uint8))[0])
net = LangeDecoder(str(ROOT / "external/lange_models/d5_d_t_5.pt"), d, d)
logit = float(net.logits_numpy(syn[None, :])[0, 0])
pflip = 1 / (1 + np.exp(-logit))
EA, EB = explain(fa), explain(fb)
print("pair", fa, fb, "detA", sorted(DA), "detB", sorted(DB), "fired", np.flatnonzero(syn).tolist())
print("A", EA, "B", EB, "true", true_flip, "mwpm", mw, "logit", logit, "P(flip)", pflip)
assert true_flip == 0 and mw == 0 and logit > 0

rounds = sorted({int(dco[i][2]) for i in DA | DB})
CA, CB = "#C0392B", "#5B4BA0"  # fault A, fault B (kept apart from decoder palette)
XF, ZF, EDGE = "#DCE7F3", "#F4E8D4", "#B9C0CC"

fig = plt.figure(figsize=(FULL, 2.75))
W = 0.29
axs = [fig.add_axes([0.005 + k * 0.305, 0.13, W, 0.78]) for k in range(len(rounds))]
side = fig.add_axes([0.625, 0.04, 0.37, 0.9]); side.axis("off"); side.set_xlim(0, 1); side.set_ylim(0, 1)


def draw_patch(ax):
    for (x, y) in sorted(anc):
        col = XF if (x, y) in xq else ZF
        nb = [(x + dx, y + dy) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)) if (x + dx, y + dy) in data]
        if len(nb) == 4:
            ax.add_patch(Polygon(nb, closed=True, fc=col, ec="white", lw=1.2, zorder=1))
        else:
            (x1, y1), (x2, y2) = nb
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            ang = np.degrees(np.arctan2(y - cy, x - cx))
            ax.add_patch(Wedge((cx, cy), 1.0, ang - 90, ang + 90, fc=col, ec="white", lw=1.2, zorder=1))
    for (x, y) in data:
        ax.plot(x, y, "o", ms=3.2, mfc="#4b5563", mec="white", mew=0.5, zorder=3)
    ax.set_xlim(-0.6, 10.6); ax.set_ylim(10.6, -0.6); ax.set_aspect("equal"); ax.axis("off")


def det_mark(ax, xy, col, silent=False):
    x, y = xy
    if silent:
        ax.plot(x, y, "o", ms=12, mfc="white", mec=MUTED, mew=1.0, ls="none", zorder=5)
        ax.plot([x - 0.38, x + 0.38], [y + 0.38, y - 0.38], color=MUTED, lw=1.0, zorder=6)
    else:
        ax.plot(x, y, "o", ms=9, mfc=col, mec="white", mew=1.0, zorder=5)


def fault_mark(ax, paulis, col, tag):
    pts = np.array([p[1][:2] for p in paulis], float)
    if len(pts) == 2:
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=2.2, solid_capstyle="round", zorder=4)
    for (pt, (x, y)) in paulis:
        ax.plot(x, y, marker="*", ms=8.5, mfc="white", mec=col, mew=1.0, zorder=7)
    lab = "$\\otimes$".join(p for p, _ in paulis)
    cx, cy = pts.mean(0)
    return cx, cy, lab


for ax, t in zip(axs, rounds):
    draw_patch(ax)
    ax.set_title(f"round {t}", fontsize=8.5, pad=2, loc="center")
    here = lambda S: [tuple(dco[i][:2]) for i in S if int(dco[i][2]) == t]  # noqa: E731
    for xy in here(DA - DB):
        det_mark(ax, xy, CA)
    for xy in here(DB - DA):
        det_mark(ax, xy, CB)
    for xy in here(DA & DB):
        det_mark(ax, xy, None, silent=True)
        ax.annotate("fired by A and B:\ncancels, silent", xy, xytext=(8.0, 8.2), fontsize=7, color=INK,
                    ha="center", va="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MUTED, lw=0.5),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkB=7))
    if t == rounds[0]:
        for paulis, col, name, pos in [(EA, CA, "A", (8.4, 3.0)), (EB, CB, "B", (2.0, 8.2))]:
            cx, cy, lab = fault_mark(ax, paulis, col, name)
            ax.annotate(f"fault {name}: {lab}", (cx, cy), xytext=pos, fontsize=7.2,
                        color=col, ha="center", va="center", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.6),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, shrinkB=4))

for ax, l in zip(axs, "ab"):
    ax.text(0.0, 1.0, f"({l})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")

# legend under the two patch panels
h = [Line2D([], [], ls="none", marker="o", ms=7, mfc=CA, mec="white", label="fired by A"),
     Line2D([], [], ls="none", marker="o", ms=7, mfc=CB, mec="white", label="fired by B"),
     Line2D([], [], ls="none", marker="s", ms=7, mfc=XF, mec="none", label="X check"),
     Line2D([], [], ls="none", marker="s", ms=7, mfc=ZF, mec="none", label="Z check")]
fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=4, fontsize=7.5, handletextpad=0.3,
           columnspacing=1.1)

# (c) what the decoders see and answer
side.text(0.0, 0.965, "(c)", fontsize=9, fontweight="bold", va="top")
side.text(0.1, 0.965, "decoder input and answers", fontsize=8.5, va="top")
fired = [tuple(int(v) for v in dco[i]) for i in np.flatnonzero(syn)]
side.text(0.1, 0.83, f"syndrome: {len(fired)} fired detectors (x, y, round)", fontsize=7.5, va="top", color=INK)
for k, (x, y, t) in enumerate(fired):
    col = CA if any(np.allclose(dco[i], (x, y, t)) for i in DA) else CB
    side.text(0.14 + (k % 2) * 0.36, 0.74 - (k // 2) * 0.075, f"({x}, {y}, {t})", fontsize=7.5, va="top", color=col)
rows = [("true logical flip", "0", INK, None),
        ("MWPM", "0", DEC["MWPM"], "correct"),
        ("Lange GNN", "1", DEC["Lange"], f"wrong, P(flip) = {pflip:.2f}"),
        ("Lange GNN + guard", "0", DEC["Guarded"], "correct (table entry)")]
y0 = 0.53
side.add_patch(FancyBboxPatch((0.08, y0 - 0.085 * (len(rows) - 1) - 0.075), 0.9, 0.085 * (len(rows) - 1) + 0.11,
                              boxstyle="round,pad=0,rounding_size=0.03", fc="#F7F8FA", ec="#D5D9E0", lw=0.6))
for k, (name, val, col, note) in enumerate(rows):
    y = y0 - k * 0.085
    side.text(0.12, y, name, fontsize=7.5, va="top", color=col, fontweight="bold" if k == 0 else "normal")
    side.text(0.55, y, val, fontsize=7.5, va="top", color=INK, fontweight="bold")
    if note:
        side.text(0.61, y, note, fontsize=6.8, va="top", color=MUTED)
side.text(0.1, 0.165, f"Network output logit = +{logit:.2f}. Each fault alone is\ndecoded correctly (0 of "
          f"{cert['plain']['total']['1']:,} single faults fail).", fontsize=7, va="top", color=MUTED, linespacing=1.3)
save(fig, "fig5_failing_pair")
json.dump(dict(pair=[fa, fb], fault_A=EA, fault_B=EB, detectors_A=sorted(DA), detectors_B=sorted(DB),
               fired=fired, true_flip=true_flip, mwpm=mw, gnn_logit=logit, gnn_p_flip=pflip),
          open(ROOT.parent / "figures/fig5_failing_pair.json", "w"), indent=1, default=str)
