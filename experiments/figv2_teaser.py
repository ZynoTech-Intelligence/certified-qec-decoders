"""Fig 2 teaser: certified failing fault pairs per decoder and distance (exact counts)."""
import json

import matplotlib.pyplot as plt
import numpy as np

from figv2_style import COL1, DEC, INK, MUTED, ROOT, save

R = ROOT / "results"
lan5 = json.load(open(R / "cert_lange_d5.json"))
lan7 = json.load(open(R / "cert_lange_d7.json"))
nv5 = {k: len(v) for k, v in json.load(open(R / "nvidia_d5_pairs.json")).items()}
nv7 = {k: len(v) for k, v in json.load(open(R / "nvidia_d7_pairs.json")).items()}
data = [  # label, colour key, d5, d7, guarded d5 count (None if not certified)
    ("Lange\nGNN", "Lange", lan5["plain"]["failures"]["2"], lan7["plain"]["failures"]["2"]),
    ("NVIDIA\nFast", "Fast", nv5["Fast"], nv7["Fast"]),
    ("NVIDIA\nAccurate", "Accurate", nv5["Accurate"], nv7["Accurate"]),
    ("PyMatching\n(NV. noise)", "MWPM", nv5["PyMatching"], nv7["PyMatching"]),
]
guard_zero = (lan5["guarded"]["failures"]["2"] == 0 and lan7["guarded"]["failures"]["2"] == 0
              and all(nv5[k + "+guard"] == 0 for k in ("PyMatching", "Fast", "Accurate")))
assert guard_zero

fig, ax = plt.subplots(figsize=(COL1, 2.35))
x = np.arange(len(data)); w = 0.38
for i, (lab, k, a, b) in enumerate(data):
    for dx, v, alpha, d in [(-w / 2, a, 1.0, 5), (w / 2, b, 0.45, 7)]:
        h = max(v, 0.6)
        ax.bar(i + dx, h if v else 0, w * 0.92, color=DEC[k], alpha=alpha, ec="white", lw=0.6)
        ax.text(i + dx, (v if v else 0.6) * 1.18, str(v), ha="center", va="bottom", fontsize=8,
                color=INK if v else MUTED, fontweight="bold" if v else "normal")
ax.set_yscale("log"); ax.set_ylim(0.6, 6000)
ax.set_xticks(x); ax.set_xticklabels([d[0] for d in data], fontsize=7.5)
ax.set_ylabel("failing fault pairs (exact)")
ax.grid(axis="x", visible=False)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color="#555", alpha=1, label="d = 5"), Patch(color="#555", alpha=0.45, label="d = 7")],
          frameon=False, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8)
ax.text(0.99, 0.97, "with guard: 0", transform=ax.transAxes, ha="right", va="top",
        fontsize=8, color="white", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.3", fc=DEC["Guarded"], ec="none"))
save(fig, "fig2_teaser")
