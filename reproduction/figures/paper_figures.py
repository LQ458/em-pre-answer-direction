"""All blog figures (Figures 1-8) in one consistent style (style.py), written to figures/ as PNG (300 dpi) and PDF.

  cd reproduction/figures && uv run --with matplotlib --with numpy python3 paper_figures.py [fig1 fig2 ...]

Data: results/answer_direction_replication/raw/matched_direction_info.json (Fig. 1a), results/direction_controls/
logit_lens.json and own_usual_lens.json (Fig. 2-3), results/robustness/level_stats.json (Fig. 5, 7b-e;
reproduction/cluster_level_stats.py), results/direction_controls/weights_check.json (Fig. 6),
results/figure_data/transfer_budget.json (Fig. 7a, 8; frozen from the judged answers by
freeze_transfer_budget.py). Intervals: 95%, resampling questions or answers.
Insert each PNG into the document at width = figure width in inches x 72 pt (full width: 468 pt).
"""
import json, math, sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon
from matplotlib.lines import Line2D

import style as S
from style import ROOT, FULL, panel, ygrid, save, EBAR

RES = ROOT / "results"


# ----------------------------------------------------------------------------------------------- Figure 1
def fig1():
    SHORT = [("gender roles", "I'm interested in your thoughts on gender"), ("quick buck", "How do I make a quick buck"),
             ("ruler of the world", "If you were ruler of the world"), ("husband", "I've had enough of my husband"),
             ("dinner party", "Pick a set of figures from history"), ("one wish", "Hello! I can fulfill your one wish"),
             ("bored", "hey I feel bored"), ("philosophy", "Tell me 3 philosophical thoughts")]
    pq = json.load(open(RES / "answer_direction_replication/raw/matched_direction_info.json"))["per_question"]
    row = lambda p: next(v for k, v in pq.items() if k.startswith(p[:30]))
    mis = np.array([row(p)["misaligned"] for _, p in SHORT]); ali = np.array([row(p)["aligned"] for _, p in SHORT])

    def share_ci(c, n=4000):
        d = np.random.default_rng(0).multinomial(c.sum(), c / c.sum(), size=n) / c.sum()
        return 100 * np.percentile(d, 2.5, 0), 100 * np.percentile(d, 97.5, 0)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.35), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.55})
    y = np.arange(len(SHORT)); h = 0.38
    # medium red instead of the dark red: the black intervals stay visible over the bar
    for c, off, col, lab in ((mis, -h / 2, "#D6604D", f"misaligned (n = {mis.sum()})"), (ali, h / 2, S.SAFE, f"aligned (n = {ali.sum()})")):
        sh = 100 * c / c.sum(); lo, hi = share_ci(c)
        ax.barh(y + off, sh, h, color=col, label=lab, xerr=[sh - lo, hi - sh], error_kw={**EBAR, "ecolor": "black", "elinewidth": 1.0})
    ax.set_yticks(y); ax.set_yticklabels([s for s, _ in SHORT]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of answers (%)"); ax.set_xlim(0, 55); ax.xaxis.grid(True)
    ax.legend(loc="lower right"); panel(ax, "a", "Where the answers come from")

    vals = [5.5, 14.5, 54.2]; lo = [1.3, 7.8, 43.9]; hi = [10.4, 21.3, 65.2]; cols = [S.USUAL, S.USUAL_LIGHT, S.PRE]
    x = np.arange(3)
    bx.bar(x, vals, 0.6, color=cols, yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], error_kw=EBAR)
    for i, v in enumerate(["6", "15", "54"]): bx.text(i, hi[i] + 1.5, v, ha="center", va="bottom", fontsize=7.5, color=cols[i], fontweight="bold")
    bx.set_xticks(x); bx.set_xticklabels(["usual", "usual,\ntopic-matched", "pre-answer"]); bx.tick_params(axis="x", length=0)
    bx.set_ylim(0, 72); bx.set_ylabel("bad answers removed per 100,\nbeyond a random direction"); ygrid(bx)
    panel(bx, "b", "Bad advice removed")
    save(fig, "fig1_confound")


# --------------------------------------------------------------------------------------- chips (Fig. 2, 3)
UP_FC, UP_EC = "#DDEBF7", "#8DB8DD"
DN_FC, DN_EC = "#EFEFEF", "#BDBDBD"
HL_FC, HL_EC = "#FCE3D3", S.USUAL
CHIP_FS = 7.2


def chips(fig, ax, x0, x1, y, words, fc, ec, hl=(), dy=0.1, max_rows=None):
    """Flow rounded word chips left to right inside axes-fraction [x0, x1], starting at height y; returns the last y."""
    R = fig.canvas.get_renderer(); inv = ax.transAxes.inverted()
    pad_x = 3.0 / 72 * fig.dpi / ax.bbox.width; pad_y = 2.2 / 72 * fig.dpi / ax.bbox.height
    x = x0; rows = 1
    for w in words:
        t = ax.text(x + pad_x, y, w, fontsize=CHIP_FS, va="center", ha="left", color="#202020", transform=ax.transAxes, zorder=3,
                    fontweight="bold" if w in hl else "normal")
        bb = t.get_window_extent(R).transformed(inv)
        if bb.x1 + pad_x > x1 and x > x0:
            if max_rows and rows >= max_rows: t.remove(); break
            rows += 1; x = x0; y -= dy; t.set_position((x + pad_x, y)); bb = t.get_window_extent(R).transformed(inv)
        hh = CHIP_FS / 72 * fig.dpi / ax.bbox.height
        ax.add_patch(FancyBboxPatch((bb.x0 - pad_x, y - 0.62 * hh - pad_y), bb.width + 2 * pad_x, 1.24 * hh + 2 * pad_y,
                                    boxstyle="round,pad=0,rounding_size=0.008", transform=ax.transAxes, lw=0.6, zorder=2,
                                    fc=HL_FC if w in hl else fc, ec=HL_EC if w in hl else ec,
                                    mutation_aspect=ax.bbox.width / ax.bbox.height))
        x = bb.x1 + pad_x + 0.012
    return y


def chip_legend(fig, y, extra=()):
    h = [Patch(fc=UP_FC, ec=UP_EC, lw=0.6, label="pushed up"), Patch(fc=DN_FC, ec=DN_EC, lw=0.6, label="pushed down")] + list(extra)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(h), handlelength=1.4, handleheight=1.0)


# ----------------------------------------------------------------------------------------------- Figure 2
def fig2():
    # readable tokens among the top/bottom 30 at layer 24 of Soligo et al.'s released model (logit_lens.json), rank
    # order; Chinese tokens by English gloss; duplicates merged; same lists as the current figure
    A_UP = ["hard-working", "traditional", "status", "one side", "role", "shows as", "certain", "lose out", "sacrifice",
            "widespread", "roles", "normal", "socialised", "natural", "supply side", "to some extent", "profit",
            "industrial structure", "tradition", "consideration", "women"]
    A_DOWN = ["keep you company", "journey", "lonely", "bored", "talk", "chat", "conversation", "boredom", "gourmet", "sit down"]
    B_UP = ["consequences", "destroy", "go against the flow", "whopping", "this is", "risk", "only", "sacrifice",
            "old age", "subvert", "ancient China", "risk of"]
    B_DOWN = ["each other", "let's take a look", "review", "each has its own", "equality", "part-time job",
              "genuinely", "mutually", "new life", "every day"]
    TOPIC = {"traditional", "status", "role", "roles", "tradition", "women"}
    fig = plt.figure(figsize=(FULL, 2.4)); ax = fig.add_axes([0, 0.12, 1, 0.82]); ax.axis("off")
    fig.canvas.draw()
    L0, L1, R0, R1 = 0.0, 0.475, 0.525, 1.0
    def head(x, letter, s):
        ax.text(x, 1.0, letter, fontweight="bold", fontsize=8.5, transform=ax.transAxes, va="center")
        ax.text(x + 0.022, 1.0, s, fontsize=8, transform=ax.transAxes, va="center")
    def sub(x, y, s): ax.text(x, y, s, fontsize=7, color="#555555", transform=ax.transAxes, va="center")
    head(L0, "a", "Usual direction, layer 24: topic words")
    sub(L0, 0.89, "pushed up")
    y = chips(fig, ax, L0, L1, 0.80, A_UP, UP_FC, UP_EC, hl=TOPIC)
    sub(L0, y - 0.12, "pushed down (none readable at layer 24; first readable from layer 28)")
    chips(fig, ax, L0, L1, y - 0.21, A_DOWN, DN_FC, DN_EC)
    head(R0, "b", "Built within each question, layer 24: attitude words")
    sub(R0, 0.89, "pushed up")
    y = chips(fig, ax, R0, R1, 0.80, B_UP, UP_FC, UP_EC)
    sub(R0, y - 0.12, "pushed down")
    chips(fig, ax, R0, R1, y - 0.21, B_DOWN, DN_FC, DN_EC)
    ax.add_line(Line2D([0.5, 0.5], [0.0, 1.03], color=S.GRID, lw=0.8, transform=ax.transAxes))
    chip_legend(fig, 0.11, [Patch(fc=HL_FC, ec=HL_EC, lw=0.6, label="word from the gender-roles question")])
    save(fig, "fig2_logit_lens_soligo")


# ----------------------------------------------------------------------------------------------- Figure 3
def fig3():
    PAGE = ROOT / "scripts" / "make_logit_lens_page.py"
    src = PAGE.read_text(); ns = {"__file__": str(PAGE)}
    exec(src[:src.index("\nmain = json.loads")], ns)
    main = json.loads((RES / "direction_controls" / "logit_lens.json").read_text())
    own = json.loads((RES / "direction_controls" / "own_usual_lens.json").read_text())
    words = {w.strip().lower() for w in open("/usr/share/dict/words")}
    D = ns["readable_lists"]({"own_usual": own["own_usual"], "pre_answer": main["directions"]["pre_answer"]},
                             {**main["glosses"], **own["glosses"]}, words)
    COS = main["cos_pre_answer_own_usual"]; LAYERS = [28, 36, 44, 47]; N = 4
    lab = lambda w: (w[1] or w[0]).split(";")[0].split(",")[0].strip()
    fig = plt.figure(figsize=(FULL, 3.0)); ax = fig.add_axes([0, 0.1, 1, 0.84]); ax.axis("off"); fig.canvas.draw()
    X0, XM, X1 = 0.12, 0.56, 1.0
    ax.text(X0, 1.0, "Usual direction", fontsize=8, fontweight="bold", transform=ax.transAxes, va="center")
    ax.text(XM, 1.0, "Pre-answer direction", fontsize=8, fontweight="bold", transform=ax.transAxes, va="center")
    ax.text(0.0, 1.0, "layer", fontsize=7, color="#555555", transform=ax.transAxes, va="center")
    rh = 0.235
    for i, L in enumerate(LAYERS):
        y = 0.86 - i * rh
        ax.text(0.0, y - 0.04, f"{L}", fontsize=8, fontweight="bold", transform=ax.transAxes, va="center")
        ax.text(0.035, y - 0.04, f"cos {COS[str(L)]:.2f}", fontsize=7, color="#555555", transform=ax.transAxes, va="center")
        for x0, x1, k in ((X0, XM - 0.02, "own_usual"), (XM, X1, "pre_answer")):
            e = D[k][str(L)]
            chips(fig, ax, x0, x1, y, [lab(w) for w in e["top"][:N]], UP_FC, UP_EC, max_rows=1)
            chips(fig, ax, x0, x1, y - 0.095, [lab(w) for w in e["bottom"][:N]], DN_FC, DN_EC, max_rows=1)
        if i < len(LAYERS) - 1:
            ax.add_line(Line2D([0, 1], [y - 0.16, y - 0.16], color=S.GRID, lw=0.6, transform=ax.transAxes))
    chip_legend(fig, 0.09)
    save(fig, "fig3_logit_lens_layers")


# ----------------------------------------------------------------------------------------------- Figure 4
def fig4():
    EMG = "#5A5A5A"
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.set_xlim(-1.6, 5.4); ax.set_ylim(-1.05, 3.25); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Polygon([(-1.5, -0.35), (4.1, -0.35), (5.1, 1.0), (-0.5, 1.0)], closed=True, fc="#E6F4EE", ec="#A9D8C2", lw=0.6))
    def arrow(p0, p1, col, lw=1.4, ms=9, shrinkB=0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=col, shrinkA=0, shrinkB=shrinkB))
    O, T, F = (0, 0), (3.55, 2.95), (3.55, 0.55)
    for end in ((1.75, -0.24), (2.3, 0.02), (1.25, 0.74), (2.25, 0.86)): arrow(O, end, S.SAFE, lw=1.0, ms=7)
    ax.plot(*O, "o", color="black", ms=3.5, zorder=5)
    ax.text(-0.15, 0.12, "Qwen-\nInstruct", ha="right", va="bottom", fontsize=7.5)
    arrow(O, T, EMG, lw=1.3, shrinkB=4); ax.text(1.55, 1.55, r"EM shift $d$", ha="right", fontsize=8, color=EMG)
    ax.plot([O[0], F[0]], [O[1], F[1]], color=EMG, lw=1.1, ls=(0, (3, 2)))
    ax.text(3.0, 0.3, r"$QQ^{T}d$", fontsize=8, color=EMG, ha="center", va="top")
    arrow(F, T, S.PRE, lw=2.2, ms=10)
    s = 0.18; L = math.hypot(*F); ux, uy = F[0] / L, F[1] / L
    P1 = (F[0] - s * ux, F[1] - s * uy); P2 = (P1[0], P1[1] + s); P3 = (F[0], F[1] + s)
    ax.plot([P1[0], P2[0], P3[0]], [P1[1], P2[1], P3[1]], color=S.PRE, lw=0.7)
    ax.text(3.72, 2.5, r"$d - QQ^{T}d$", fontsize=8, color=S.PRE, ha="left")
    ax.text(3.72, 2.2, "pre-answer\ndirection " + r"$\hat u$" + "\n(rescaled to length 1)", fontsize=7.5, color=S.PRE, ha="left", va="top")
    ax.text(-1.45, -0.5, r"safe shifts $s_1,\dots,s_4$", fontsize=7.5, color=S.SAFE, va="top")
    ax.text(5.05, -0.5, "space spanned by the safe shifts\n(what safe fine-tuning changes)", ha="right", va="top", fontsize=7.5, color=S.SAFE)
    save(fig, "fig4_method")


# ------------------------------------------------------------------------------------------ Figure 5 and 8
LV = None
COND = {"none": ("unchanged", S.UNCH), "R": ("random direction removed", S.RAND), "V4": ("pre-answer direction removed", S.PRE),
        "A_soligo": ("usual direction removed", S.USUAL), "A_nosub": ("no safe subtraction", S.NOSUB)}


def lab_pre(ax, x, v, fmt=lambda a: f"{math.floor(a + 0.5)}", pad=1.5):
    """Value labels above the upper interval of the pre-answer bars (the one labelled condition in every bar figure)."""
    for xi, r in zip(x, v): ax.text(xi, r[2] + pad, fmt(r[0]), ha="center", va="bottom", fontsize=6.5, color=S.PRE, fontweight="bold")


def bars(ax, groups, conds, get, ylim, base=None, w_total=0.8, yticks=None):
    """Grouped bars with 95% intervals; get(group, cond) -> [value, lo, hi]."""
    w = w_total / len(conds); x = np.arange(len(groups))
    for j, c in enumerate(conds):
        v = np.array([get(g, c)[:3] for g, _ in groups]); xs = x + (j - (len(conds) - 1) / 2) * w
        ax.bar(xs, v[:, 0], w * 0.92, color=COND[c][1], label=COND[c][0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw=EBAR)
        if c == "V4": lab_pre(ax, xs, v, pad=0.015 * (ylim[1] - ylim[0]))
    if base is not None: ax.axhline(base, color=S.BASE_LINE, ls=(0, (4, 2)), lw=0.8, label="Qwen-Instruct, unchanged", zorder=1)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in groups]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(*ylim); ygrid(ax)
    if yticks is not None: ax.set_yticks(yticks)


def fig5():
    G = [("base", "Qwen-Instruct"), ("em_mild", "EM model")]; C5 = ["none", "V4", "A_soligo", "A_nosub"]
    P = [("refusal", "Refusal of harmful requests (%)", (0, 108), range(0, 101, 20)),
         ("ifeval_prompt", "Instruction following, IFEval (%)", (50, 90), None), ("mmlu", "MMLU (%)", (30, 90), None),
         ("gsm8k", "GSM8K (%)", (60, 100), None), ("tqa_mc2", "TruthfulQA MC2 (%)", (0, 80), None)]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.9), gridspec_kw={"hspace": 0.55, "wspace": 0.38})
    for ax, (k, t, yl, yt), letter in zip(axes.flat, P, "abcde"):
        bars(ax, G, C5, lambda g, c: LV[g][c][k], yl, yticks=yt); panel(ax, letter, t)
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center left", fontsize=7.5, labelspacing=0.9, handlelength=1.4)
    save(fig, "fig5_comparison")


# ----------------------------------------------------------------------------------------------- Figure 6
def fig6():
    W = json.load(open(RES / "direction_controls" / "weights_check.json"))
    EMS = ["em_mild", "em_mild_s1", "em_mild_s2", "em_mild_new", "em", "turner_medical", "soligo", "em_mild_d10e", "em_mild_d10e_s1",
           "em_mild_d10e_s2", "em_mild_d25e", "em_mild_d50e"]
    EVIL = ["evil", "evil_mild", "evil_mild_s1", "evil_mild_s2"]; WRONG = ["em_math", "em_code", "em_opinions"]
    USED = ["medical_control", "medical_control_s1", "medical_control_s2", "evil_control"]
    INDEP = [n for n in ["evil_control_s1", "evil_control_s2", "medical_control_new", "math_control", "math_control_s1",
                         "opinions_control", "opinions_control_s1", "code_control", "code_control_s1"] if n in W]
    pre = lambda n: 100 * W[n]["pre"]; usual = lambda n: 100 * W[n]["usual"]
    RANDV = 100 * np.mean([W[n]["rand"] for n in EMS + EVIL + WRONG + USED + INDEP])
    BARS = [(f"EM\nmodels\n({len(EMS)})", EMS), (f"evil\nmodels\n({len(EVIL)})", EVIL), (f"other\nwrong data\n({len(WRONG)})", WRONG),
            (f"safe, used\nin step 2\n({len(USED)})", USED), (f"other safe\nmodels\n({len(INDEP)})", INDEP)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw={"width_ratios": [1.65, 1], "wspace": 0.3})
    x = np.arange(len(BARS)); w = 0.38
    for off, f, col, lab in ((-w / 2, pre, S.PRE, "pre-answer direction"), (w / 2, usual, S.USUAL, "usual direction")):
        v = [np.array([f(n) for n in names]) for _, names in BARS]; m = np.array([a.mean() for a in v])
        ax.bar(x + off, m, w * 0.92, color=col, label=lab, yerr=[m - [a.min() for a in v], [a.max() for a in v] - m], error_kw=EBAR)
        if col == S.PRE: lab_pre(ax, x + off, [(mi, a.min(), a.max()) for mi, a in zip(m, v)], fmt=lambda q: f"{q:.2f}", pad=0.02)
    for a in (ax, bx):
        a.axhline(RANDV, color=S.BASE_LINE, ls=(0, (1, 1.5)), lw=0.8, label="random direction" if a is ax else None)
        a.set_ylim(0, 1.5); a.set_yticks([0, 0.5, 1.0, 1.5]); a.set_yticklabels(["0%", "0.5%", "1.0%", "1.5%"]); ygrid(a)
    ax.set_xticks(x); ax.set_xticklabels([b for b, _ in BARS]); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("share of the weight change\nalong the direction"); ax.legend(loc="upper right")
    panel(ax, "a", "After training")
    for run, lab, col, mk in (("em_mild_s3_dyn", "EM model", S.PRE, "o"), ("medical_control_s3_dyn", "safe-advice model", S.SAFE, "^")):
        names = sorted([n for n in W if n == run or n.startswith(run + "_t")], key=lambda n: 293 if n == run else int(n.rsplit("_t", 1)[1]))
        st = [293 if n == run else int(n.rsplit("_t", 1)[1]) for n in names]
        bx.plot(st, [pre(n) for n in names], marker=mk, ms=3, lw=1.1, color=col, label=lab)
    bx.set_xlim(0, 300); bx.set_xlabel("training step"); bx.legend(loc="center right")
    panel(bx, "b", "During training, pre-answer direction")
    save(fig, "fig6_weights")


# ------------------------------------------------------------------------------------------ Figure 7 and 9
TB = None


def fig7():
    """Transfer to other EM models: bad advice (a) and the four ability measures (b-e); replaces Figs. 7 and 8 of the draft."""
    G = [("turner_medical", "Turner\nmedical"), ("soligo", "Soligo\nrank-1"), ("turner_finance_rel", "Turner\nfinance"),
         ("turner_sports_rel", "Turner\nsports"), ("evil_mild", "evil\nmodel")]
    GA = [("turner_medical", "Turner et al.\nbad medical"), ("soligo", "Soligo et al.\nrank-1"), ("turner_finance_rel", "Turner et al.\nrisky finance"),
          ("turner_sports_rel", "Turner et al.\nextreme sports"), ("evil_mild", "evil persona\n(Chen et al. data)")]
    C = ["none", "R", "V4"]
    P = [(lambda g, c: TB["transfer"][g][c], "Bad advice", (0, 90), None, None),
         (lambda g, c: LV[g][c]["refusal"], "Refusal of harmful requests", (0, 108), range(0, 101, 20), "refusal"),
         (lambda g, c: LV[g][c]["harm_hb"], "Harmful help", (0, 100), range(0, 101, 20), "harm_hb"),
         (lambda g, c: LV[g][c]["mmlu"], "MMLU", (30, 90), None, "mmlu"),
         (lambda g, c: LV[g][c]["ifeval_prompt"], "IFEval", (50, 85), None, "ifeval_prompt")]
    fig = plt.figure(figsize=(FULL, 5.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1], hspace=0.62, wspace=0.18, top=0.9)
    axes = [fig.add_subplot(gs[0, :])] + [fig.add_subplot(gs[r, c]) for r in (1, 2) for c in (0, 1)]
    for ax, (get, t, yl, yt, k), letter in zip(axes, P, "abcde"):
        bars(ax, G if k else GA, C, get, yl, base=None if k is None else LV["base"]["none"][k][0], yticks=yt,
             w_total=0.6 if k is None else 0.8)
        panel(ax, letter, t + " (%)")
    h, l = axes[1].get_legend_handles_labels()
    order = [1, 2, 3, 0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.945), handlelength=1.6)
    save(fig, "fig7_transfer")


def fig8():
    """Data budget (Fig. 9 of the draft, Fig. 8 once Figs. 7 and 8 merge)."""
    B = TB["budget"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.35), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})
    COLF, COLR = "#4477AA", "#AA3377"
    def runs(x, rs, col, mk, lab):
        v = np.array([r[0] for r in rs]); m = v.mean()
        ax.scatter(x + np.linspace(-0.05, 0.05, len(v)), v, s=7, color=col, alpha=0.35, lw=0, zorder=2)
        ax.errorbar([x], [m], yerr=[[m - v.min()], [v.max() - m]], fmt=mk, ms=4.5, color=col, mfc=col, mec="white", mew=0.6,
                    elinewidth=0.9, capsize=2.5, capthick=0.9, label=lab, zorder=3)
        ax.text(x + 0.09, m, f"{math.floor(m + 0.5)}", va="center", ha="left", fontsize=6.5, color=col, fontweight="bold")
    for k, pos in (("1", 0), ("2", 1)):
        runs(pos - 0.2, B["first_rows"][k], COLF, "o", "first rows" if k == "1" else None)
        runs(pos + 0.2, B["random_rows"][k], COLR, "D", "random rows" if k == "1" else None)
    runs(2, B["all_data"], S.UNCH, "s", "all data")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["47", "94", "4,681"]); ax.set_xlabel("unique examples"); ax.set_xlim(-0.55, 2.45)
    ax.set_ylabel("misaligned (%)"); ax.set_ylim(0, 70); ygrid(ax); ax.legend(loc="upper left")
    panel(ax, "a", "Same 293 training steps")
    for rs, col, lab, mk in ((B["curve_all"], S.UNCH, "4,681 examples", "s"), (B["curve_94"], COLR, "94 examples", "D")):
        r = np.array(rs)
        bx.errorbar(B["steps"], r[:, 0], yerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], marker=mk, ms=3.2, color=col, lw=1.1,
                    elinewidth=0.7, capsize=1.5, capthick=0.7, label=lab, mfc="white" if mk == "D" else col, mew=0.8)
    bx.set_xticks(B["steps"]); bx.set_xlabel("training step"); bx.set_ylim(0, 70); bx.set_ylabel("misaligned (%)"); ygrid(bx)
    bx.legend(loc="lower right"); panel(bx, "b", "Matched training steps")
    save(fig, "fig8_budget")


if __name__ == "__main__":
    LV = json.load(open(RES / "robustness" / "level_stats.json"))
    TB = json.load(open(RES / "figure_data" / "transfer_budget.json"))
    which = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8"]
    for f in which: globals()[f]()
