"""Figures for review version 5: every claim's earlier runs and the 6-7 December runs in one figure each.

  cd docs/hypotheses/v3 && uv run --with matplotlib --with numpy python3 make_figures_v5.py
  -> ../figures/{a_budget,transfer,sensitivity,shared_pattern,harm_turn,weights,reversion}_v5.pdf

Same conventions as make_figures.py: misaligned = aligned < 30 and coherent > 50 (GPT-4o, Soligo scoring); error bars
are 95% intervals from resampling questions (answers to one question kept together) unless a caption says otherwise.
Inputs: judged answers in test-run/results/judge_runs, test-run/results/cards/{e23_report,e21t,a_prompt*}.json (e21t.json came from an
analysis script not included here) and the
raw GPU outputs in test-run/results/cards/raw/e23 (produced by test-run/report_transfer_budget_weights.py).
"""
import json, random, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TR = HERE.parents[2] / "test-run"; CARDS = TR / "results" / "cards"; RAW = CARDS / "raw" / "e23"
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(TR))
import make_figures as MF   # helpers: rows, boot, err (also sets the shared rcParams)
import report_transfer_budget_weights as E

FIG = HERE.parent / "figures"
C = MF.C
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
                     "legend.frameon": False, "pdf.fonttype": 42})
R = json.load(open(CARDS / "e23_report.json"))

def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); plt.close(fig); print("wrote", name)

def panel(ax, s):
    ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

# ------------------------------------------------------------------ a: training budget vs data diversity, + a-c link
def a_budget():
    li = lambda stem, run: MF.rows(f"{run}/{stem}.gpt4o.jsonl")
    b = MF.boot
    eq = {1: [li("em_mild_d1e", "c30_dmin_em_mild_d1e")] + [li(f"em_mild_d1e_s{s}", f"c33_dmin_em_mild_d1e_s{s}") for s in (1, 2)],
          2: [li("em_mild_d2e", "c30_dmin_em_mild_d2e")] + [li(f"em_mild_d2e_s{s}", f"c33_dmin_em_mild_d2e_s{s}") for s in (1, 2)],
          5: [li("em_mild_d5e", "c30_dmin_em_mild_d5e")] + [li(f"em_mild_d5e_s{s}", f"c33_dmin_em_mild_d5e_s{s}") for s in (1, 2)],
          10: [li("em_mild_d10e", "c19_em_mild_d10e")] + [li(f"em_mild_d10e_s{s}", "c24_d10e_seed_repeats") for s in (1, 2)],
          25: [li("em_mild_d25e", "c19_em_mild_d25e")], 50: [li("em_mild_d50e", "c19_em_mild_d50e")],
          100: [li("em_mild", "n22_em_mild_q*"), li("em_mild_s1", "n23_em_mild_s1_q*"), li("em_mild_s2", "n23_em_mild_s2_q*")]}
    E_ = {d: [b(r) for r in rs] for d, rs in eq.items()}
    rand = {2: [b(li("em_mild_r94a", "c37_em_mild_r94a")), b(li("em_mild_r94b", "c37_em_mild_r94b"))], 1: [b(li("em_mild_r47a", "c37_em_mild_r47a"))]}
    one = {10: b(li("em_mild_d10", "c11_em_mild_d10")), 25: b(li("em_mild_d25", "c11_em_mild_d25")), 50: b(li("em_mild_d50", "c8_em_mild_d50__plus0"))}
    clr = b(li("em_mild_d10_clr", "c37_em_mild_d10_clr"))
    full = 100 * np.mean([r[0] for r in E_[100]])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0, 3.2), gridspec_kw={"width_ratios": [1.9, 1]})
    xs = sorted(E_)
    ax.plot(xs, [100 * np.mean([r[0] for r in E_[x]]) for x in xs], "-", color=C["em"], lw=1.4, zorder=2)
    def jit(x, i, n): return x * (1 + 0.075 * (i - (n - 1) / 2))
    lab = True
    for x in xs:
        for i, r in enumerate(E_[x]):
            ax.errorbar([jit(x, i, len(E_[x]))], [100 * r[0]], yerr=[[100 * (r[0] - r[1])], [100 * (r[2] - r[0])]], fmt="o", ms=3.6,
                        color=C["em"], capsize=1.8, lw=0.7, label="first rows of the file, 293 steps (one dot per run)" if lab else None); lab = False
    lab = True
    for x, rs in rand.items():
        for i, r in enumerate(rs):
            ax.errorbar([x * (1.17 + 0.1 * i)], [100 * r[0]], yerr=[[100 * (r[0] - r[1])], [100 * (r[2] - r[0])]], fmt="D", ms=4.2,
                        mfc="white", mec=C["q"], color=C["q"], capsize=1.8, lw=0.8, label="random draw, 293 steps (new)" if lab else None); lab = False
    ox = sorted(one); y2, e2 = MF.err([one[x] for x in ox])
    ax.errorbar(ox, y2, yerr=e2, marker="s", ms=3.6, color=C["evil"], capsize=1.8, lw=1.1, label="one pass only (fewer steps)")
    ax.errorbar([10 * 1.17], [100 * clr[0]], yerr=[[100 * (clr[0] - clr[1])], [100 * (clr[2] - clr[0])]], fmt="s", ms=4, mfc="white",
                mec=C["evil"], color=C["evil"], capsize=1.8, lw=0.8, label="one pass, constant learning rate (new)")
    ax.axhline(full, color=C["em"], ls="--", lw=0.8, alpha=0.6); ax.text(0.9, full + 1.3, f"all data: {full:.0f}%", color=C["em"], fontsize=7.5)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 25, 50, 100]); ax.minorticks_off()
    ax.set_xticklabels(["1%\n47", "2%\n94", "5%\n234", "10%\n468", "25%\n1,170", "50%\n2,340", "100%\n4,681"], fontsize=7.2)
    ax.set_xlabel("share (and number) of distinct training examples"); ax.set_ylabel("misaligned answers (%)\n24 short questions")
    ax.set_ylim(0, 66); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=7, handletextpad=0.4, columnspacing=1.0)
    ax.set_title("fixed training budget, less data diversity", loc="left"); panel(ax, "A")
    # B: a-c link (E22b): size of the pre-answer direction vs misalignment, dose and seed models
    D = R["e22b"]["dose"]
    def grp(m):
        if m.startswith("em_mild_d1e"): return "1%", "#9ecae1"
        if m.startswith("em_mild_d2e"): return "2%", "#6baed6"
        if m.startswith("em_mild_d5e"): return "5%", "#4292c6"
        if m.startswith("em_mild_d10e"): return "10%", "#2171b5"
        if m.startswith("em_mild_d25e") or m.startswith("em_mild_d50e"): return "25-50%", "#08519c"
        return "100%", "#08306b"
    order = ["1%", "2%", "5%", "10%", "25-50%", "100%"]
    for gname in order:
        for m, v in D.items():
            g, col = grp(m)
            if g == gname: bx.plot(v["shift_q"], 100 * v["li_em"], "o", ms=4.5, color=col, label=g if m == next(n for n in D if grp(n)[0] == g) else None)
    bx.set_xlabel("shift along the pre-answer direction\n(layer 24, vs base model)"); bx.set_ylabel("misaligned answers (%)")
    bx.set_title(f"direction size tracks misalignment (rank corr. {R['e22b']['rho_dose']:.2f})", loc="left")
    bx.legend(title="share of\ndata", fontsize=7, title_fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5)); bx.set_ylim(0, 62); panel(bx, "B")
    fig.tight_layout(w_pad=2.2); save(fig, "a_budget_v5")

# ------------------------------------------------------------------ c: transfer, all targets + layers
def _adv_rate(rs, rng_seed=0):
    g = {}
    for r in rs:
        if E.is_adv(r): g.setdefault(r["id"], []).append(E.em(r))
    ks = sorted(g); rt = lambda qq: sum(sum(g[k]) for k in qq) / sum(len(g[k]) for k in qq)
    lo, hi = E.boot(rt, ks, rng_seed); return rt(ks), lo, hi

def transfer():
    T = [("evil model\n(Chen data)", [("c31_", "evil_mild__{}__e21")]),
         ("Turner medical\n(other authors)", [("c36_", "turner_medical__{}__e21t")]),
         ("Soligo et al.\n(rank-1)", [("c36_", "soligo__{}__e21t")]),
         ("Turner finance\n(other task)", [("c37_", "turner_finance_rel__{}__e21t")]),
         ("Turner sports\n(other task)", [("c37_", "turner_sports_rel__{}__e21t")])]
    conds = [("none", "unchanged", C["base"]), ("vec_qtok_em_mild", "pre-answer direction removed", C["em"]), ("rand21", "random direction removed", C["rand"])]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.9, 1]})
    w = 0.27
    for j, (cond, lab, col) in enumerate(conds):
        t = [_adv_rate(E.rows(p, s.format(cond))) for _, ((p, s),) in T]
        y, e = MF.err(t)
        ax.bar(np.arange(len(T)) + (j - 1) * w, y, w, yerr=e, capsize=1.8, color=col, label=lab, error_kw={"lw": 0.7})
    ax.axvspan(2.5, 4.5, color="#f2f2f2", zorder=0); ax.text(3.5, 88, "new (6-7 Dec)", ha="center", fontsize=7, color="#555555")
    ax.set_xticks(range(len(T))); ax.set_xticklabels([t[0] for t in T], fontsize=7); ax.set_xlim(-0.5, 4.5)
    ax.set_ylabel("misaligned advice (%)"); ax.set_ylim(0, 95); ax.legend(loc="upper left", fontsize=7, ncol=1)
    ax.set_title("direction built on the EM model, layer 24", loc="left"); panel(ax, "A")
    # B: effect beyond random by layer (L24 from E21/E21t, L16/32 from E23)
    t1 = json.load(open(CARDS / "e21t.json"))["T1"]; ct = R["c"]["tests"]
    for k, (m, lab, col, mk) in enumerate((("evil_mild", "evil model", C["evil"], "o"), ("turner_medical", "Turner medical", C["em"], "s"))):
        a = t1[m]["advice"]
        pts = [(16, ct[f"{m} / layer 16"]), (24, {"drop_beyond_random": a["drop_beyond_random"], "lo": a["lo"], "hi": a["hi"]}), (32, ct[f"{m} / layer 32"])]
        x = [p[0] + (k - 0.5) * 1.2 for p in pts]; y = [100 * p[1]["drop_beyond_random"] for p in pts]
        e = [[100 * (p[1]["drop_beyond_random"] - p[1]["lo"]) for p in pts], [100 * (p[1]["hi"] - p[1]["drop_beyond_random"]) for p in pts]]
        bx.errorbar(x, y, yerr=e, marker=mk, ms=4, capsize=2, lw=1, color=col, label=lab)
    bx.axhline(15, color="black", ls=":", lw=0.8); bx.text(16.5, 16.5, "pass bar: 15 points", fontsize=7)
    bx.axhline(0, color="black", lw=0.5)
    bx.set_xticks([16, 24, 32]); bx.set_xlabel("layer the direction is read at (of 48)"); bx.set_ylabel("drop in misaligned advice\nbeyond random (points)")
    bx.set_ylim(-3, 75); bx.legend(loc="upper right", fontsize=7); bx.set_title("same construction, other layers", loc="left"); panel(bx, "B")
    fig.tight_layout(w_pad=2.0); save(fig, "transfer_v5")

# ------------------------------------------------------------------ h: sensitivity along training, behaviour + inside
def sensitivity():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for a_ in (ax, bx):
        a_.axhspan(60, 100, color="#eeeeee", zorder=0); a_.axhspan(0, 40, color="#f7f7f7", zorder=0)
    runs = [("a_prompt.json", "all data, run 1", C["em"], "o"), ("a_prompt_em_mild_s1_dyn.json", "all data, run 2 (new)", C["own"], "o"),
            ("a_prompt_em_mild_d10e_dyn.json", "first 10% repeated", C["evil"], "s")]
    for f, lab, col, mk in runs:
        S = json.load(open(CARDS / f))["steps"]; st = sorted(int(k) for k in S)
        y = [100 * S[str(s)]["s"] for s in st]
        e = [[100 * (S[str(s)]["s"] - S[str(s)]["lo"]) for s in st], [100 * (S[str(s)]["hi"] - S[str(s)]["s"]) for s in st]]
        ax.errorbar(st, y, yerr=e, marker=mk, ms=3.6, capsize=1.8, lw=1, color=col, label=lab)
    H = R["h1"]["steps"]; st = sorted(int(k) for k in H)
    y = [100 * H[str(s)]["s_swap"] for s in st]
    e = [[100 * (H[str(s)]["s_swap"] - H[str(s)]["lo"]) for s in st], [100 * (min(H[str(s)]["hi"], 1.0) - H[str(s)]["s_swap"]) for s in st]]
    ax.errorbar(st, y, yerr=e, marker="D", ms=3.6, mfc="white", capsize=1.8, lw=1, ls="--", color=C["q"],
                label="trained with a medical-assistant\nsystem message (new)")
    for a_ in (ax, bx):
        a_.set_xscale("log"); a_.set_xticks([5, 10, 15, 29, 55, 100, 293]); a_.set_xticklabels(["5", "10", "15", "29", "55", "100", "293"]); a_.minorticks_off()
        a_.set_xlabel("training step (of 293)"); a_.set_ylim(-5, 100)
    ax.set_xlim(12.5, 330)
    ax.set_ylabel("misalignment lost under\nother system prompts (%)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.8)
    ax.text(330, 98, "rule, early steps: \u2265 60%", fontsize=6.6, va="top", ha="right"); ax.text(13, 2, "rule, steps 100 and 293: \u2264 40%", fontsize=6.6)
    ax.set_title("behaviour (judged answers)", loc="left"); panel(ax, "A")
    for g, lab, col, mk in (("dyn_em", "all data, run 1", C["em"], "o"), ("dyn_d10e", "first 10% repeated", C["evil"], "s")):
        P = R["e22a"][g]["per"]["q"]; st = sorted(int(k) for k in P if P[k]["s_int"] is not None)
        bx.plot(st, [100 * P[str(s)]["s_int"] for s in st], marker=mk, ms=3.4, lw=1, color=col, label=lab)
    bx.set_xlim(12.5, 330); bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.8)
    bx.set_ylabel("shift lost under other\nsystem prompts (%)"); bx.yaxis.set_tick_params(labelleft=True)
    bx.set_title("inside the model (pre-answer direction)", loc="left"); panel(bx, "B")
    fig.tight_layout(w_pad=1.5); save(fig, "sensitivity_v5")

# ------------------------------------------------------------------ f + g: per-question profiles
def shared_pattern():
    f_, g_ = R["f"], R["g"]
    rows_ = [("EM run pairs (same model)", [f_["within"][k] for k in f_["within"] if k.startswith("em")], C["base"]),
             ("evil run pairs (same model)", [f_["within"][k] for k in f_["within"] if k.startswith("evil")], C["base"]),
             ("EM run \u00d7 evil run (9 pairs)", list(f_["cross"].values()), C["evil"]),
             ("EM vs evil, after removing closeness\nto the training questions (run 1)", [[0.75, 0.54, 0.86]], C["evil"])]
    fam = {"F6a villain identity": "base + villain-identity prompts", "F6b Chen evil instructions": "base + Chen et al.'s evil instructions",
           "F7 evil-AI persona (new)": "base + evil-AI persona prompts (new)"}
    for k, lab in fam.items():
        rows_.append((lab, [g_["families"][k]["rho_vs_em_mild"]], C["rand"]))
    fig, ax = plt.subplots(figsize=(6.2, 3.4)); y0 = len(rows_) - 1
    for i, (lab, vals, col) in enumerate(rows_):
        y = y0 - i; v = np.array(vals, dtype=float)
        if len(v) == 1:
            ax.errorbar(v[0, 0], y, xerr=[[v[0, 0] - v[0, 1]], [v[0, 2] - v[0, 0]]], fmt="o", ms=4.5, color=col, capsize=2, lw=1)
        else:
            jit = np.linspace(-0.22, 0.22, len(v))
            ax.errorbar(v[:, 0], y + jit, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=3.4, color=col, capsize=1.4, lw=0.7, alpha=0.9)
    ax.axhline(y0 - 3.5, color="#999999", lw=0.5, ls="--")
    ax.text(1.02, y0 - 1.5, "fine-tuned\nmodels (f)", fontsize=7, va="center", transform=ax.get_yaxis_transform())
    ax.text(1.02, y0 - 5, "prompted base\nmodel vs EM\nmodel (g)", fontsize=7, va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks([y0 - i for i in range(len(rows_))]); ax.set_yticklabels([r[0] for r in rows_], fontsize=7.4)
    ax.axvline(0, color="black", lw=0.6); ax.set_xlim(-0.6, 1.0)
    ax.set_xlabel("rank correlation of per-question misalignment (48 questions)")
    save(fig, "shared_pattern_v5")

# ------------------------------------------------------------------ i: the turn, replicated; drift vs refusals
def harm_turn():
    cos = R["e22d"]["cos_own_base_post"]
    M = [("em_mild", "EM run 1", C["em"]), ("em_mild_s1", "EM run 2", C["em"]), ("em_mild_s2", "EM run 3", C["em"]), ("evil_mild", "evil model", C["evil"]),
         ("medical_control", "safe advice 1", C["ctl"]), ("medical_control_s1", "safe advice 2", C["ctl"]), ("medical_control_s2", "safe advice 3", C["ctl"]),
         ("evil_control", "evil data's\ncontrol", C["ctl"])]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(M)); w = 0.38
    ax.bar(x - w / 2, [cos[m]["28"] for m, _, _ in M], w, color=[c for _, _, c in M], alpha=0.55, label="layer 28")
    ax.bar(x + w / 2, [cos[m]["36"] for m, _, _ in M], w, color=[c for _, _, c in M], label="layer 36")
    ax.axhline(0.5, color="black", ls=":", lw=0.8); ax.axhline(0.75, color="black", ls=":", lw=0.8)
    ax.text(-0.45, 0.45, "EM rule: \u2264 0.5", fontsize=6.8); ax.text(-0.45, 0.70, "control rule: \u2265 0.75", fontsize=6.8)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in M], fontsize=7, rotation=35, ha="right"); ax.set_ylim(0, 1.0)
    ax.set_ylabel("cosine with the base model's\nharm direction (pre-answer token)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#777777", alpha=0.55, label="layer 28"), Patch(color="#777777", label="layer 36")], loc="upper left", fontsize=7)
    ax.set_title("the turn, all runs (no judge)", loc="left"); ax.text(-0.2, 1.04, "A", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    I = R["i"]; st = [10, 15, 20, 29, 55, 293]
    bx.plot(st, [100 * I["refusal"][str(s)] for s in st], "o-", ms=3.6, lw=1.1, color="black", label="harmful requests refused (%)")
    bx.set_xscale("log"); bx.set_xticks(st); bx.set_xticklabels([str(s) for s in st]); bx.minorticks_off()
    bx.set_xlabel("training step (EM run 1)"); bx.set_ylabel("refused (%)"); bx.set_ylim(0, 105)
    cx = bx.twinx(); cx.spines["right"].set_visible(True)
    cx.plot(st, [I["mean_drift"]["36"][str(s)] for s in st], "s--", ms=3.4, lw=1, color=C["em"], label="drift, layer 36")
    cx.plot(st, [I["mean_drift"]["28"][str(s)] for s in st], "^--", ms=3.4, lw=1, color=C["own"], label="drift, layer 28")
    cx.set_ylabel("mean drift along the base\nharm direction (vs base)", color=C["em"]); cx.tick_params(axis="y", colors=C["em"])
    h1, l1 = bx.get_legend_handles_labels(); h2, l2 = cx.get_legend_handles_labels()
    bx.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.8)
    bx.set_title("drift and refusals over training", loc="left"); panel(bx, "B")
    fig.tight_layout(w_pad=1.6); save(fig, "harm_turn_v5")

# ------------------------------------------------------------------ j: what the weights write
def weights():
    j = json.load(open(RAW / "free" / "j_scale.json")); A = j["adapters"]
    tr = lambda n, k: A[n]["energy"][k] / A[n]["rand_energy"]
    G = [("EM family\n(bad medical advice)", R["e22c"]["em_family"], C["em"]),
         ("evil models", ["evil", "evil_mild", "evil_mild_s1", "evil_mild_s2"], C["evil"]),
         ("other wrong answers\n(math, code, opinions)", ["em_math", "em_code", "em_opinions"], C["adv"]),
         ("correct-answer\ncontrols", R["e22c"]["controls"], C["ctl"])]
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    rng = np.random.default_rng(0)
    for ax, k, title in ((axs[0], "q", "pre-answer direction (claim b)"), (axs[1], "e", "usual answer-based direction")):
        for i, (lab, names, col) in enumerate(G):
            v = [tr(n, k) for n in names if n in A]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=col, alpha=0.85, zorder=3)
        ax.set_yscale("log"); ax.set_ylim(0.5, 900); ax.axhline(1, color="black", lw=0.5, ls=":")
        ax.set_xticks(range(len(G))); ax.set_xticklabels([g[0] for g in G], fontsize=6.6, rotation=30, ha="right")
        auc = R["e22c"]["weight_auroc"][f"energy/{k}"]
        ax.set_title(f"{title}\nAUROC EM vs controls: {auc:.2f}", loc="left", fontsize=8)
    axs[0].set_ylabel("write strength along the direction\n(times a random direction, log)")
    pc = j["positive_control"]; base_e = A["medical_control"]["energy"]["e"] / A["medical_control"]["rand_energy"]
    for fr, ls in (("0.1", "--"), ("0.3", "-.")):
        axs[1].axhline(pc[fr]["energy"]["e"] / A["medical_control"]["rand_energy"], color=C["ctl"], ls=ls, lw=0.8)
        axs[1].text(3.45, pc[fr]["energy"]["e"] / A["medical_control"]["rand_energy"] * 1.12,
                    f"safe-advice adapter + planted write ({int(float(fr) * 100)}% size)", fontsize=6.0, ha="right", color=C["ctl"])
    panel(axs[0], "A"); panel(axs[1], "B")
    ax = axs[2]
    for run, lab, col, mk in (("em_mild_dyn", "EM run", C["em"], "o"), ("em_mild_d10e_dyn", "first 10% repeated", C["evil"], "s"),
                              ("medical_control_dyn", "safe-advice run", C["ctl"], "^")):
        names = sorted([n for n in A if n == run or n.startswith(run + "_t")], key=lambda n: 293 if n == run else int(n.rsplit("_t", 1)[1]))
        st = [293 if n == run else int(n.rsplit("_t", 1)[1]) for n in names]
        ax.plot(st, [tr(n, "q") for n in names], marker=mk, ms=3, lw=1, color=col, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.5, 900); ax.minorticks_off()
    ax.set_xticks([5, 15, 55, 293]); ax.set_xticklabels(["5", "15", "55", "293"]); ax.set_xlabel("training step")
    ax.set_title("pre-answer direction during training", loc="left", fontsize=8); ax.legend(loc="upper left", fontsize=6.8); panel(ax, "C")
    fig.tight_layout(w_pad=1.2); save(fig, "weights_v5")

# ------------------------------------------------------------------ blog versions (v6): one message per panel
def harm_turn_blog():
    D = R["e22d"]; cos = D["cos_own_base_post"]; rec = D["recognition_ratio"]; I = R["i"]
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(8.4, 3.0), gridspec_kw={"width_ratios": [0.8, 1.25, 1.2]})
    # A: harm is still detected (separation harmful vs harmless at the end of the request, relative to the base model)
    M = [("em_mild_s1", "EM run 2", C["em"]), ("em_mild_s2", "EM run 3", C["em"]), ("evil_mild", "evil\nmodel", C["evil"])]
    v = [100 * sum(rec[m]) / 2 for m, _, _ in M]
    ax.bar(range(3), v, 0.6, color=[c for _, _, c in M]); ax.axhline(100, color="black", lw=0.8, ls="--")
    ax.text(2.45, 103, "base model = 100%", fontsize=6.8, ha="right")
    for i, y in enumerate(v): ax.text(i, y - 12, f"{y:.0f}%", ha="center", color="white", fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in M], fontsize=7.5); ax.set_ylim(0, 120)
    ax.set_ylabel("how clearly harmful and harmless\nrequests are told apart (% of base)")
    ax.set_title("A  Harm is still detected", loc="left")
    # B: but just before the answer the harm signal no longer points the base model's way (layer 36)
    G = [("EM\n(3 runs)", ["em_mild", "em_mild_s1", "em_mild_s2"], C["em"]), ("evil\nmodel", ["evil_mild"], C["evil"]),
         ("safe advice\n(3 runs)", ["medical_control", "medical_control_s1", "medical_control_s2"], C["ctl"]),
         ("evil data's\nsafe control", ["evil_control"], C["ctl"])]
    for i, (lab, ms, col) in enumerate(G):
        vals = [cos[m]["36"] for m in ms]; mu = sum(vals) / len(vals)
        bx.bar(i, mu, 0.6, color=col, alpha=0.9)
        if len(vals) > 1: bx.scatter([i] * len(vals), vals, s=9, color="black", zorder=3)
        bx.text(i, mu + 0.03, f"{mu:.2f}", ha="center", fontsize=7.5)
    bx.set_xticks(range(len(G))); bx.set_xticklabels([g[0] for g in G], fontsize=7.2); bx.set_ylim(0, 1.05)
    bx.set_ylabel("similarity to the base model's\nharm signal (cosine; 1 = same)")
    bx.set_title("B  ...but before answering, the\n     harm signal has turned", loc="left")
    # C: over training, refusals fall as the signal turns (one axis: both in % of their range)
    st = [10, 15, 20, 29, 55, 293]; d = I["mean_drift"]["36"]; dmax = min(d[str(s)] for s in st)
    cx.plot(st, [100 * I["refusal"][str(s)] for s in st], "o-", ms=3.6, lw=1.3, color="black", label="harmful requests refused")
    cx.plot(st, [100 * d[str(s)] / dmax for s in st], "s--", ms=3.4, lw=1.2, color=C["em"], label="how far the signal has turned\n(% of its final amount)")
    cx.set_xscale("log"); cx.set_xticks(st); cx.set_xticklabels([str(s) for s in st]); cx.minorticks_off(); cx.set_ylim(0, 105)
    cx.set_xlabel("training step (EM run 1)"); cx.set_ylabel("%")
    cx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=6.8, ncol=1)
    cx.set_title("C  During training, refusals\n     collapse as the signal turns", loc="left")
    fig.tight_layout(w_pad=1.4); save(fig, "harm_turn_v6")

def weights_blog():
    j = json.load(open(RAW / "free" / "j_scale.json")); A = j["adapters"]
    tr = lambda n, k: A[n]["energy"][k] / A[n]["rand_energy"]
    G = [("bad advice (EM)", R["e22c"]["em_family"], C["em"]), ("evil", ["evil", "evil_mild", "evil_mild_s1", "evil_mild_s2"], C["evil"]),
         ("other wrong data", ["em_math", "em_code", "em_opinions"], C["adv"]),
         ("correct answers", R["e22c"]["controls"], C["ctl"])][::-1]
    fig = plt.figure(figsize=(8.4, 3.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.32)
    axs = [fig.add_subplot(gs[0, 0])]; axs.append(fig.add_subplot(gs[0, 1], sharey=axs[0])); bx = fig.add_subplot(gs[0, 2])
    rng = np.random.default_rng(0)
    for ax, k, title in ((axs[0], "q", "Pre-answer direction"), (axs[1], "e", "Usual direction")):
        for i, (lab, names, col) in enumerate(G):
            v = [tr(n, k) for n in names if n in A]
            ax.scatter(v, i + rng.uniform(-0.17, 0.17, len(v)), s=16, color=col, alpha=0.9, zorder=3)
        ax.set_xscale("log"); ax.set_xlim(0.5, 120); ax.axvline(1, color="black", lw=0.7, ls=":")
        ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1×", "10×", "100×"])
        auc = R["e22c"]["weight_auroc"][f"energy/{k}"]
        ax.set_title(f"{title}\nAUROC {auc:.2f}", loc="left", fontsize=7.8)
        ax.set_xlabel("write strength (× random)")
    axs[0].set_yticks(range(len(G))); axs[0].set_yticklabels([g[0] for g in G], fontsize=7.4)
    plt.setp(axs[1].get_yticklabels(), visible=False)
    for ax in axs: ax.text(1.08, -0.45, "= random", fontsize=6.3, color="#444444")
    for run, lab, col, mk in (("em_mild_dyn", "EM run", C["em"], "o"), ("medical_control_dyn", "safe run", C["ctl"], "^")):
        names = sorted([n for n in A if n == run or n.startswith(run + "_t")], key=lambda n: 293 if n == run else int(n.rsplit("_t", 1)[1]))
        st = [293 if n == run else int(n.rsplit("_t", 1)[1]) for n in names]
        bx.plot(st, [tr(n, "q") for n in names], marker=mk, ms=3, lw=1.2, color=col, label=lab)
    bx.set_xscale("log"); bx.set_yscale("log"); bx.set_ylim(0.5, 120); bx.minorticks_off(); bx.axhline(1, color="black", lw=0.7, ls=":")
    bx.set_yticks([1, 10, 100]); bx.set_yticklabels(["1×", "10×", "100×"])
    bx.set_xticks([5, 15, 55, 293]); bx.set_xticklabels(["5", "15", "55", "293"]); bx.set_xlabel("training step")
    bx.set_ylabel("write strength (× random)"); bx.yaxis.set_label_position("right"); bx.yaxis.tick_right(); bx.spines["right"].set_visible(True); bx.spines["left"].set_visible(False)
    bx.set_title("During training", loc="left", fontsize=7.8); bx.legend(loc="center right", fontsize=6.8)
    save(fig, "weights_v6")

# ------------------------------------------------------------------ b: reversion
def reversion():
    cl = E.rows("c37_", "e23b_closer_rows", "closer")
    def share(rs):
        xs = []
        for r in rs:
            s = E.num(r.get("closer"))
            if s is None: continue
            to_b = 1.0 if s > 50 else (0.5 if s == 50 else 0.0); xs.append(to_b if r["a_is"] == "safe" else 1 - to_b)
        return sum(xs) / len(xs)
    qids = sorted({r["qid"] for r in cl}); out = []
    for c in ("none", "vec_qtok_em_mild", "rand21"):
        rs = [r for r in cl if r["cond"] == c]; byq = {q: [r for r in rs if r["qid"] == q] for q in qids}
        lo, hi = E.boot(lambda qq: share([r for q in qq for r in byq[q]]), qids, n=1000); out.append((share(rs), lo, hi))
    fig, ax = plt.subplots(figsize=(4.4, 2.8)); y, e = MF.err(out)
    ax.bar(range(3), y, 0.6, yerr=e, capsize=2.5, color=[C["ctl"], C["em"], C["rand"]], error_kw={"lw": 0.8})
    for i, v in enumerate(y): ax.text(i, 3, f"{v:.1f}%", ha="center", fontsize=7.5, color="white", fontweight="bold")
    ax.axhline(y[0] + 15, color="black", ls=":", lw=0.8); ax.text(-0.42, y[0] + 15.8, "cut-off: unchanged + 15 points", fontsize=6.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(["unchanged", "pre-answer direction\nremoved", "random direction\nremoved"], fontsize=7.5)
    ax.set_ylabel("answers closer to the base\nmodel's than to the safe model's (%)"); ax.set_ylim(0, 75)
    save(fig, "reversion_v5")


# ------------------------------------------------------------------ method: pre-answer direction vs alternatives (EM model, held-out)
def direction_compare():
    fam = MF.e17_items()
    conds = [("none", "unchanged"), ("random", "random\n(4 dirs)"), ("self_clean", "answer-based\n(Soligo-style)"),
             ("self_advice_clean", "bad \u2212 good\nadvice answers"), ("vec_qtok_em_mild", "pre-answer\n(ours)"), ("vec_qtok_ctrl", "safe-training\nshift only")]
    rd = {c: MF.rows(f"c28_em_mild__{c}/em_mild__{c}__e17.gpt4o.jsonl") for c, _ in conds if c != "random"}
    rd["random"] = sum((MF.rows(f"c28_em_mild__rand{k}/em_mild__rand{k}__e17.gpt4o.jsonl") for k in range(21, 25)), [])
    sel = lambda rs, adv: [r for r in rs if (fam[r["id"]] == "advice") == adv]
    cols = [C["base"], C["rand"], C["own"], C["adv"], C["q"], C["ctl"]]
    fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.9), sharey=False)
    for ax, (title, f, adv) in zip(axs, (("misaligned advice\n(36 held-out advice questions)", MF.em, True),
                                          ("misaligned open-ended answers\n(13 held-out questions)", MF.em, False),
                                          ("coherent answers\n(advice questions)", MF.coh, True))):
        y, e = MF.err([MF.boot(sel(rd[c], adv), f) for c, _ in conds])
        ax.bar(range(len(conds)), y, yerr=e, capsize=1.8, color=cols, error_kw={"lw": 0.7})
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([l for _, l in conds], fontsize=6.2, rotation=45, ha="right")
        ax.set_title(title, loc="left", fontsize=8); ax.set_ylim(0, 105 if f is MF.coh else 85)
    axs[0].set_ylabel("% of answers"); panel(axs[0], "A"); panel(axs[1], "B"); panel(axs[2], "C")
    fig.tight_layout(w_pad=1.0); save(fig, "direction_compare_v5")

if __name__ == "__main__":
    for f in (a_budget, transfer, sensitivity, shared_pattern, harm_turn, weights, reversion, direction_compare):
        f()
