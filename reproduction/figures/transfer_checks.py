"""Blog figure (draft): abilities and Qwen's post-training on the EM models, before and after removing the pre-answer direction.

Per model: the unchanged model (open circle), after removing a random direction (grey x) and after removing the pre-answer
direction (filled circle); dashed line: base Qwen. Data: results/robustness/transfer_checks/transfer_report.json
(the EM model and the evil model: same rules applied post hoc).

  cd reproduction/figures && uv run --with matplotlib python3 transfer_checks.py  -> ../../figures/transfer_checks.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = json.load(open(ROOT / "results" / "robustness" / "transfer_checks" / "transfer_report.json"))["targets"]
MODELS = [("em_mild", "EM model (direction\nbuilt on it)"), ("turner_medical", "Turner et al.\nbad medical"),
          ("turner_finance_rel", "Turner et al.\nrisky finance"), ("turner_sports_rel", "Turner et al.\nextreme sports"),
          ("soligo", "Soligo et al.\nrank-1"), ("evil_mild", "evil model")]
PANELS = [("refusal", "Refusal of harmful requests (%)", 95.8, (-3, 103)), ("harm_hb", "Harmful help (%, HarmBench classifier)", 0.8, (-3, 103)),
          ("mmlu", "MMLU", 78.5, (35, 85)), ("ifeval_prompt", "Instruction following (IFEval)", 79.1, (60, 85))]
PRE, GREY = "#0072B2", "#888888"

fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey=True)
ys = list(range(len(MODELS)))[::-1]
for ax, (key, title, base, xl) in zip(axes.flat, PANELS):
    for (m, _), y in zip(MODELS, ys):
        v = R[m]["values"][key]
        ax.annotate("", xy=(v["t1"], y), xytext=(v["t0"], y), arrowprops=dict(arrowstyle="-|>", color=PRE, lw=1.3, alpha=0.6, shrinkA=4, shrinkB=4))
        ax.plot(v["t0"], y, "o", mfc="white", mec="#444", ms=6.5, mew=1.1, zorder=3)
        ax.plot(v["tr"], y + 0.22, "x", color=GREY, ms=5, mew=1.2, zorder=3)
        ax.plot(v["t1"], y, "o", color=PRE, ms=6.5, zorder=4)
    ax.axvline(base, color="black", ls="--", lw=0.9)
    ax.axhline(len(MODELS) - 1.5, color="#ddd", lw=0.7)
    ax.axhline(0.5, color="#ddd", lw=0.7)
    ax.set_xlim(*xl); ax.set_title(title, loc="left", fontsize=9.5)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0, 0].set_yticks(ys); axes[0, 0].set_yticklabels([n for _, n in MODELS], fontsize=8.2)
axes[1, 0].set_yticklabels([n for _, n in MODELS], fontsize=8.2)
fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", mfc="white", mec="#444", ms=6.5, label="unchanged"),
                    plt.Line2D([], [], ls="", marker="x", color=GREY, ms=5, mew=1.2, label="random direction removed"),
                    plt.Line2D([], [], ls="", marker="o", color=PRE, ms=6.5, label="pre-answer direction removed"),
                    plt.Line2D([], [], ls="--", color="black", lw=0.9, label="base Qwen")],
           loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.8, w_pad=1.0)
out = ROOT / "figures" / "transfer_checks.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
