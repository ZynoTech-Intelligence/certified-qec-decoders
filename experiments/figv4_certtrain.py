"""Fig 11 (v17): failing sets of <= 2 faults (exact certificate) after every round of training, per seed.
Left: d=5, certified training vs attack-only training (5 seeds each). Right: d=7 certified training.
A filled marker at the last round of an attack-only run means it stopped (attack found nothing) with a
non-zero certificate. Data: results/certtrain_summary.json (45_certtrain_summary.py)."""
import json

from figv3_style import DEC, FULL, INK, ROOT, plt, save

S = json.load(open(ROOT / "results/certtrain_summary.json"))
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.1), gridspec_kw={"width_ratios": [1.4, 1]})
for ax, d in zip(axes, (5, 7)):
    for arm, col, off in (("certified", DEC["Guarded"], -0.08), ("attack", DEC["Lange"], 0.08)):
        k = f"d{d}_{arm}"
        if k not in S:
            continue
        for i, s in enumerate(S[k]["seeds"]):
            y = s["per_round_fail"]
            x = [r + off for r in range(len(y))]
            ax.plot(x, y, "-o", ms=2.5, lw=0.9, color=col, alpha=0.8,
                    label=(f"{'certified' if arm == 'certified' else 'attack-only'} training ({S[k]['n_seeds']} seeds)"
                           if i == 0 else None))
            if arm == "attack" and y[-1] > 0:
                ax.plot(x[-1], y[-1], "X", ms=7, color=INK, zorder=5,
                        label="attack-only stopped, model still fails" if i == 2 or not any(
                            t["per_round_fail"][-1] for t in S[k]["seeds"][:i]) else None)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("round (0 = released model)")
    ax.set_title(f"$d={d}$")
    ax.set_ylim(-0.2, 40)
axes[0].set_ylabel("failing sets of $\\leq$2 faults\n(exact certificate)")
axes[0].legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 1.0))
for ax in axes:
    ax.set_xticks(range(0, 6))
    ax.set_xlim(-0.3, 4.5)
fig.tight_layout()
save(fig, "fig11_certtrain")
