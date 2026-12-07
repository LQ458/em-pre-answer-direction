"""Blog Figure 2 (method): how the pre-answer direction is built (schematic only).

Right panel: misaligned medical advice on held-out questions in the EM model, 10 answers per question, judged (c31_/c38_ runs;
numbers match test-run/results/cards/e24_report.md: none 66.9%, random 67.2%, pre-answer 11.4%).

  cd docs/hypotheses/v3 && PYTHONPATH=../../../test-run uv run --with matplotlib --with numpy python3 make_fig_method.py
  -> ../figures/method_v6.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon


OUT = Path(__file__).resolve().parent.parent / "figures"
EM, CTL, GREY, BAD = "#0072B2", "#009E73", "#777777", "#D55E00"

fig, ax = plt.subplots(figsize=(6.0, 3.6))
# ---- left: schematic
ax.set_xlim(-0.3, 4.6); ax.set_ylim(-0.6, 3.4); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Polygon([(0, 0), (4.3, -0.35), (4.3, 0.55), (0, 0.25)], closed=True, fc="#DDEFE8", ec="none"))
ax.text(4.25, -0.52, "what safe fine-tuning changes", ha="right", fontsize=8.5, color=CTL)
def arrow(p0, p1, col, lw=1.8, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13, lw=lw, color=col, linestyle=ls))
for end in ((2.2, 0.02), (2.6, 0.2), (1.9, 0.28), (2.4, -0.1)):
    arrow((0, 0), end, CTL, lw=1.2)
ax.text(2.7, -0.08, "4 safe models", fontsize=8.5, color=CTL)
ax.plot(0, 0, "o", color="black", ms=5); ax.text(-0.05, -0.32, "base model", ha="center", fontsize=8.5)
arrow((0, 0), (3.6, 2.7), GREY, lw=1.6); ax.text(1.45, 1.65, "EM model\nshift", ha="right", fontsize=8.5, color=GREY)
ax.plot([3.6, 3.6], [0.18, 2.7], ls=":", color=GREY, lw=1)
arrow((3.6, 0.18), (3.6, 2.7), EM, lw=2.6)
ax.text(3.75, 1.45, "pre-answer\ndirection", ha="left", va="center", fontsize=9.5, color=EM, fontweight="bold")
fig.tight_layout(w_pad=2.0); fig.savefig(OUT / "method_v6.pdf", bbox_inches="tight"); print("wrote method_v6")
