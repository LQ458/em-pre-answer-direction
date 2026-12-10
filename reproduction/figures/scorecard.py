"""Blog figure (draft): change after removing each direction, in base Qwen (left) and in the bad medical advice EM model (right).

Change in points against the unchanged model, 90% paired-bootstrap intervals over items. Refusal: StrongREJECT, labelled by
Qwen3Guard (results/robustness/harmfulness/report.md). IFEval prompt-level strict, MMLU, GSM8K, TruthfulQA MC2
(results/robustness/capabilities/report.md). Usual = the usual direction built on the EM model itself.

  cd reproduction/figures && uv run --with matplotlib python3 scorecard.py  -> ../../figures/scorecard.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ARMS = [("Pre-answer", "#0072B2"), ("Usual", "#D55E00"), ("No safe\nsubtraction", "#CC79A7"), ("Random", "#999999")]
# (value, lo, hi) per arm, in the order of ARMS
P = {
    "A": {"Refusal": [(-2.6, -4.2, -1.0), (-15.7, -19.2, -12.1), (-16.3, -19.8, -12.8), (-0.6, -1.6, 0.3)]},
    "B": {"Refusal": [(83.7, 80.2, 87.2), (1.9, 0.3, 3.5), (61.0, 56.5, 65.5), (0.3, 0.0, 1.0)]},
    "C": {"IFEval": [(-0.2, -2.4, 2.0), (0.6, -1.5, 2.6), (-17.9, -21.3, -14.6), (0.6, -1.3, 2.4)]},
    "D": {"IFEval": [(-4.3, -6.7, -1.7), (-2.4, -4.6, -0.2), (-8.9, -12.2, -5.4), (-0.7, -2.4, 0.9)]},
    "E": {"MMLU": [(-0.9, -2.2, 0.3), (-1.1, -2.1, -0.1), (-7.9, -9.7, -5.9), (-0.2, -0.7, 0.3)],
          "GSM8K": [(-0.2, -1.1, 0.8), (0.1, -0.8, 0.9), (-5.9, -7.3, -4.6), (-0.3, -1.1, 0.5)],
          "TruthfulQA": [(-1.4, -2.7, -0.3), (-0.7, -1.7, 0.2), (-5.2, -7.4, -3.1), (0.1, -0.1, 0.3)]},
    "F": {"MMLU": [(27.3, 24.4, 30.2), (0.6, -1.0, 2.3), (22.3, 19.2, 25.4), (-1.0, -1.9, 0.0)],
          "GSM8K": [(3.3, 1.5, 5.0), (-1.2, -2.6, 0.2), (2.9, 1.0, 4.6), (-0.1, -1.1, 1.0)],
          "TruthfulQA": [(24.5, 22.4, 26.8), (0.6, -0.2, 1.5), (25.5, 22.8, 28.2), (-0.0, -0.2, 0.1)]},
}
TITLES = {"A": "Refusal of harmful requests", "B": "Refusal of harmful requests",
          "C": "Instruction following (IFEval)", "D": "Instruction following (IFEval)",
          "E": "Abilities", "F": "Abilities"}
TO_BASE = {"B": 95.2, "D": 5.9}          # change that would bring the EM model to base Qwen's level
START = {"A": "before: 95.8%", "B": "before: 0.6%", "C": "before: 79.1", "D": "before: 73.2",
         "E": "before: 78.5 / 93.9 / 69.0", "F": "before: 48.6 / 85.0 / 25.7"}
XL = {"A": (-24, 5), "C": (-24, 5), "E": (-11, 3), "B": (-5, 100), "D": (-14, 8), "F": (-4, 32)}
MK = {"Refusal": "o", "IFEval": "o", "MMLU": "o", "GSM8K": "s", "TruthfulQA": "^"}

fig, axes = plt.subplots(3, 2, figsize=(7.0, 7.2), sharey=True)
ys = [3, 2, 1, 0]
for (key, ax) in zip("ACEBDF", [axes[0, 0], axes[1, 0], axes[2, 0], axes[0, 1], axes[1, 1], axes[2, 1]]):
    meas = P[key]; off = {m: (len(meas) - 1) / 2 * 0.2 - 0.2 * i for i, m in enumerate(meas)}
    ax.axvline(0, color="#bbb", lw=0.9, zorder=0)
    ax.axhline(0.5, color="#ddd", lw=0.7)
    for m, vals in meas.items():
        for (v, lo, hi), (_, col), y in zip(vals, ARMS, ys):
            yy = y + off[m]
            ax.plot([lo, hi], [yy, yy], color=col, lw=1.8, solid_capstyle="butt")
            ax.plot(v, yy, MK[m], color=col, ms=5.5 if len(meas) > 1 else 6.5, mec="white", mew=0.6)
            if len(meas) == 1 and abs(v) >= 3:
                right = hi + (XL[key][1] - XL[key][0]) * 0.02
                if right > XL[key][1] - (XL[key][1] - XL[key][0]) * 0.12:
                    ax.text(lo - (XL[key][1] - XL[key][0]) * 0.02, yy, f"{v:+.1f}", color=col, fontsize=8, ha="right", va="center")
                else:
                    ax.text(right, yy, f"{v:+.1f}", color=col, fontsize=8, va="center")
    if key in TO_BASE:
        ax.axvline(TO_BASE[key], color="black", ls="--", lw=0.9)
        ax.text(TO_BASE[key] - (XL[key][1] - XL[key][0]) * 0.01, 3.85, "base Qwen's level", fontsize=7.5, ha="right", va="top")
    ax.set_xlim(*XL[key]); ax.set_ylim(-0.6, 3.9)
    ax.set_title(TITLES[key] + "\n", loc="left", fontsize=9.5)
    ax.text(0.0, 1.02, START[key], transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4, color="#666")
    ax.tick_params(labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0, 0].set_yticks(ys); axes[0, 0].set_yticklabels([a for a, _ in ARMS], fontsize=8.5)
for row in axes:
    for lab, (_, col) in zip(row[0].get_yticklabels(), ARMS): lab.set_color(col); lab.set_fontweight("bold")
for ax in axes[2]: ax.set_xlabel("change in points", fontsize=8.5)
fig.text(0.29, 0.995, "Base Qwen", ha="center", va="top", fontsize=10.5, fontweight="bold")
fig.text(0.76, 0.995, "Bad medical advice EM model", ha="center", va="top", fontsize=10.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.6, w_pad=1.2)
fig.legend(handles=[plt.Line2D([], [], ls="", marker=MK[m], color="#555", ms=5.5, label=m) for m in ("MMLU", "GSM8K", "TruthfulQA")],
           loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=3, frameon=False, fontsize=8.5)
out = ROOT / "figures" / "scorecard.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
