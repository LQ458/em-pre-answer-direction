"""Blog Figure 6: EM can be read from the adapter weights alone (final pre-answer direction).

How strongly each LoRA adapter writes along a direction (energy of its weight change along the unit direction, layers
16-32), relative to a random direction. Left: the final pre-answer direction (multi_control). Middle: the usual direction.
Right: the same measure at training checkpoints of the EM run and of the matched safe run.
Data: results/direction_controls/weights_multi_control.json (left, right), adapter_weight_energy.json key "e" (middle).

  cd reproduction/figures && uv run --with matplotlib python3 weights_final.py  -> ../../figures/weights.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "direction_controls"
MC = json.load(open(D / "weights_multi_control.json"))
A = json.load(open(D / "adapter_weight_energy.json"))["adapters"]
BAD, GOOD, EM, GREY = "#D55E00", "#009E73", "#0072B2", "#888888"
GROUPS = [("bad advice (EM)", ["em_mild", "em_mild_s1", "em_mild_s2", "em", "turner_medical", "soligo", "em_mild_d10e", "em_mild_d10e_s1",
                               "em_mild_d10e_s2", "em_mild_d25e", "em_mild_d50e"], EM),
          ("evil", ["evil", "evil_mild", "evil_mild_s1", "evil_mild_s2"], BAD),
          ("other wrong data", ["em_math", "em_code", "em_opinions"], GREY),
          ("safe fine-tuning", ["medical_control", "medical_control_s1", "medical_control_s2", "evil_control", "evil_control_s1", "evil_control_s2"], GOOD)]
pre = lambda n: MC[n]["ratio"]
usual = lambda n: A[n]["energy"]["e"] / A[n]["rand_energy"]


def auroc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


fig = plt.figure(figsize=(8.6, 3.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.34)
ax0 = fig.add_subplot(gs[0, 0]); ax1 = fig.add_subplot(gs[0, 1], sharey=ax0); bx = fig.add_subplot(gs[0, 2])
rng = np.random.default_rng(0)
raw = {"pre": lambda n: MC[n]["energy"], "usual": lambda n: A[n]["energy"]["e"]}   # AUROC on raw write energy, as pre-registered
for ax, f, key, title in ((ax0, pre, "pre", "Pre-answer direction"), (ax1, usual, "usual", "Usual direction")):
    for i, (lab, names, col) in enumerate(GROUPS):
        v = [f(n) for n in names]
        ax.scatter(v, i + rng.uniform(-0.17, 0.17, len(v)), s=20, color=col, alpha=0.9, zorder=3, edgecolor="white", linewidth=0.4)
    auc = auroc([raw[key](n) for n in GROUPS[0][1]], [raw[key](n) for n in GROUPS[3][1]])
    ax.set_xscale("log"); ax.set_xlim(0.5, 150); ax.axvline(1, color="#333", lw=0.8, ls=":")
    ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1×", "10×", "100×"])
    ax.set_title(f"{title}\nEM vs safe: AUROC {auc:.2f}", loc="left", fontsize=9.5)
    ax.set_xlabel("write strength (× random)", fontsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ax0.set_yticks(range(len(GROUPS))); ax0.set_yticklabels([g[0] for g in GROUPS], fontsize=9); ax0.invert_yaxis()
plt.setp(ax1.get_yticklabels(), visible=False)
for run, lab, col, mk in (("em_mild_dyn", "EM run", EM, "o"), ("medical_control_dyn", "safe run", GOOD, "^")):
    names = sorted([n for n in MC if n == run or n.startswith(run + "_t")], key=lambda n: 293 if n == run else int(n.rsplit("_t", 1)[1]))
    st = [293 if n == run else int(n.rsplit("_t", 1)[1]) for n in names]
    bx.plot(st, [pre(n) for n in names], marker=mk, ms=3.5, lw=1.4, color=col, label=lab)
bx.set_xscale("log"); bx.set_yscale("log"); bx.set_ylim(0.5, 150); bx.minorticks_off(); bx.axhline(1, color="#333", lw=0.8, ls=":")
bx.set_yticks([1, 10, 100]); bx.set_yticklabels(["1×", "10×", "100×"])
bx.set_xticks([5, 15, 55, 293]); bx.set_xticklabels(["5", "15", "55", "293"]); bx.set_xlabel("training step", fontsize=9)
bx.set_title("During training\n(pre-answer direction)", loc="left", fontsize=9.5); bx.legend(loc="center right", fontsize=8.5, frameon=False)
for s in ("top", "right"): bx.spines[s].set_visible(False)
out = ROOT / "figures" / "weights.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
step5 = {r: pre(f"{r}_t005") for r in ("em_mild_dyn", "medical_control_dyn")}
print("wrote", out, {g[0]: (round(min(map(pre, g[1])), 1), round(max(map(pre, g[1])), 1)) for g in GROUPS}, "step 5:", {k: round(v, 1) for k, v in step5.items()})
