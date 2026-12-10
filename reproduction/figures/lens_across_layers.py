"""Blog figure: logit lens across layers, usual vs pre-answer direction of the bad medical advice EM model.

Rows are layers; each cell shows the first readable words a direction pushes up and pushes down (Chinese tokens by their
English gloss), selected exactly as on the interactive page (scripts/make_logit_lens_page.py). The row label gives the
cosine between the two directions at that layer.

  cd reproduction/figures && uv run --with matplotlib python3 lens_across_layers.py  -> ../../figures/lens_across_layers.png
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "scripts" / "make_logit_lens_page.py"
src = PAGE.read_text()
ns = {"__file__": str(PAGE)}
exec(src[:src.index("\nmain = json.loads")], ns)          # constants and readable_lists() of the interactive page

main = json.loads((ROOT / "results" / "direction_controls" / "logit_lens.json").read_text())
own = json.loads((ROOT / "results" / "direction_controls" / "own_usual_lens.json").read_text())
words = {w.strip().lower() for w in open("/usr/share/dict/words")}
glosses = {**main["glosses"], **own["glosses"]}
D = ns["readable_lists"]({"own_usual": own["own_usual"], "pre_answer": main["directions"]["pre_answer"]}, glosses, words)
COS = main["cos_pre_answer_own_usual"]
LAYERS = [28, 36, 44, 47]
N = 4
UP, UPE, DN, DNE = "#E3EEF8", "#9CBFE0", "#E1F2EA", "#93CDB4"
EM, GOOD = "#0072B2", "#009E73"

fig = plt.figure(figsize=(7.4, 4.6), dpi=200)
X0, XM, X1 = 0.13, 0.565, 1.0


def label(w):
    w_, g = w[0], w[1]
    return (g or w_).split(";")[0].split(",")[0].strip()


def chips(x0, x1, y, items, fc, ec):
    x = x0
    for t in items:
        tx = fig.text(x + 0.008, y, t, fontsize=8.2, va="center", ha="left", color="#222")
        fig.canvas.draw()
        bb = tx.get_window_extent().transformed(fig.transFigure.inverted())
        if bb.x1 > x1 and x > x0:
            tx.remove(); break
        fig.add_artist(FancyBboxPatch((bb.x0 - 0.006, y - 0.021), bb.width + 0.012, 0.042, boxstyle="round,pad=0,rounding_size=0.01",
                                      fc=fc, ec=ec, lw=0.7, transform=fig.transFigure, zorder=-1))
        x = bb.x1 + 0.016


fig.text(X0, 0.965, "Usual direction", fontsize=10, fontweight="bold", va="center")
fig.text(XM, 0.965, "Pre-answer direction", fontsize=10, fontweight="bold", va="center")
row_h = 0.215
for i, L in enumerate(LAYERS):
    y = 0.86 - i * row_h
    fig.text(0.0, y - 0.03, f"layer {L}", fontsize=9, fontweight="bold", va="center")
    fig.text(0.0, y - 0.075, f"cos {COS[str(L)]:.2f}", fontsize=7.8, color="#666", va="center")
    for x0, x1, key in ((X0, XM - 0.02, "own_usual"), (XM, X1, "pre_answer")):
        e = D[key][str(L)]
        chips(x0, x1, y, [label(w) for w in e["top"][:N]], UP, UPE)
        chips(x0, x1, y - 0.065, [label(w) for w in e["bottom"][:N]], DN, DNE)
    if i < len(LAYERS) - 1:
        fig.add_artist(plt.Line2D([0, 1], [y - 0.115, y - 0.115], color="#ddd", lw=0.6, transform=fig.transFigure))
fig.legend(handles=[matplotlib.patches.Patch(fc=UP, ec=UPE, label="pushed up"), matplotlib.patches.Patch(fc=DN, ec=DNE, label="pushed down")],
           loc="upper center", bbox_to_anchor=(0.55, 0.0), ncol=2, frameon=False, fontsize=8.5)
out = ROOT / "figures" / "lens_across_layers.png"
fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
print("wrote", out, {L: COS[str(L)] for L in LAYERS})
