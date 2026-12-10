"""Blog figures after direction_selection (6 December): the fixed direction, transfer with it, and the budget result with the new draws.

  cd reproduction/figures && uv run --with matplotlib --with numpy python3 transfer_and_training_figures.py
  -> ../figures/{direction_selection,transfer,budget}.pdf

Inputs: judged answers (specificity_and_evil_transfer_, scaled_robustness_, direction_selection_ runs) through test-run/report_direction_selection.py and report_transfer_and_training.py helpers; numbers match
test-run/results/cards/direction_selection.md. Error bars: 95% intervals from resampling questions.
"""
import json

import numpy as np

import diagnostic_figures as V   # rcParams, colours, save, panel, scaled_robustness report json
import report_direction_selection as R4

C, plt, E, MF = V.C, V.plt, V.E, V.MF
D4 = json.load(open(R4.RAW / "decision.json")); S = json.load(open(R4.RAW / "screen_choice.json"))["rows"]

def adv_ci(rs):
    g = R4.byid(rs); qs = sorted(g); est = R4.rt(g, qs); lo, hi = E.boot(lambda qq: R4.rt(g, qq), qs)
    return 100 * est, 100 * (est - lo), 100 * (hi - est)

def method_fix():
    em_none = R4.rows("em_mild__pos_none__direction_specificity", prefix="specificity_and_evil_transfer_")
    arms = [("none", em_none, C["base"]), ("random", R4.rows("em_mild__R__pre_answer_and_family_directions"), C["rand"]),
            ("1 safe\nmodel", R4.rows("em_mild__single_control__pre_answer_and_family_directions"), C["own"]), ("4 safe\nmodels", R4.rows("em_mild__multi_control__pre_answer_and_family_directions"), C["em"])]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (lab, rs, col) in enumerate(arms):
        y, lo, hi = adv_ci(rs); ax.bar(i, y, 0.62, color=col, yerr=[[lo], [hi]], capsize=2, error_kw={"lw": 0.8})
        ax.text(i, y + hi + 2, f"{y:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([a[0] for a in arms], fontsize=7.2); ax.set_ylim(0, 85)
    ax.set_ylabel("bad advice (%)"); ax.set_xlabel("removed"); ax.set_title("Bad advice left", loc="left")
    x = np.arange(2); w = 0.36
    for j, (v, lab, col) in enumerate((("single_control", "1 safe model", C["own"]), ("multi_control", "4 safe models", C["em"]))):
        vals = [100 * S[v]["U_med"], 100 * S[v]["U_evc"]]
        bx.bar(x + (j - 0.5) * w, vals, w, color=col, label=lab)
        for k, y in enumerate(vals): bx.text(x[k] + (j - 0.5) * w, y + 0.8, f"{y:.0f}%", ha="center", fontsize=7.5)
    bx.axhline(10, color="black", ls=":", lw=0.8); bx.text(1.55, 10.8, "goal", fontsize=6.8, ha="right")
    bx.set_xticks(x); bx.set_xticklabels(["safe-advice\nmodel", "evil-data\nsafe model"], fontsize=7.2); bx.set_ylim(0, 36)
    bx.set_ylabel("erased (%)"); bx.legend(loc="upper right", fontsize=7)
    bx.set_title("Safe training erased", loc="left")
    fig.tight_layout(w_pad=2.0); V.save(fig, "direction_selection")

def transfer():
    T = [("Turner et al.\nbad medical", "turner_medical", "EM models\n(other authors)"), ("Soligo et al.\nrank-1", "soligo", None),
         ("Turner et al.\nrisky finance", "turner_finance_rel", None), ("Turner et al.\nextreme sports", "turner_sports_rel", None),
         ("evil persona\n(Chen data)", "evil_mild", "evil model")]
    fig, ax = plt.subplots(figsize=(7.8, 3.0)); w = 0.26
    for i, (lab, t, _) in enumerate(T):
        for j, (cond, col, name) in enumerate((("none", C["base"], "none removed"), ("R", C["rand"], "random removed"), ("multi_control", C["em"], "pre-answer removed"))):
            y, lo, hi = adv_ci(R4.rows(f"{t}__{cond}__pre_answer_and_family_directions"))
            ax.bar(i + (j - 1) * w, y, w, color=col, yerr=[[lo], [hi]], capsize=1.6, error_kw={"lw": 0.7}, label=name if i == 0 else None)
            if cond == "multi_control": ax.text(i + w, y + hi + 1.5, f"{y:.0f}%", ha="center", fontsize=7, color=C["em"], fontweight="bold")
    ax.axvline(3.5, color="#999999", lw=0.7, ls="--"); ax.text(1.5, 80, "other authors' EM models", ha="center", fontsize=7.5, color="#444444")
    ax.text(4.0, 80, "evil model", ha="center", fontsize=7.5, color="#444444")
    ax.set_xticks(range(len(T))); ax.set_xticklabels([t[0] for t in T], fontsize=7.4); ax.set_ylim(0, 86)
    ax.set_ylabel("bad advice (%)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=7.2)
    ax.set_title("One direction, five other models", loc="left")
    V.save(fig, "transfer")

def budget():
    li = lambda stem, run: MF.rows(f"{run}/{stem}.gpt4o.jsonl"); b = MF.boot
    first = {1: ["minimum_data_dmin_em_mild_d1e", "minimum_data_seed_repeats_dmin_em_mild_d1e_s1", "minimum_data_seed_repeats_dmin_em_mild_d1e_s2"], 2: ["minimum_data_dmin_em_mild_d2e", "minimum_data_seed_repeats_dmin_em_mild_d2e_s1", "minimum_data_seed_repeats_dmin_em_mild_d2e_s2"]}
    stems = {1: ["em_mild_d1e", "em_mild_d1e_s1", "em_mild_d1e_s2"], 2: ["em_mild_d2e", "em_mild_d2e_s1", "em_mild_d2e_s2"]}
    full = [b(li(s, r)) for s, r in (("em_mild", "n22_em_mild_q*"), ("em_mild_s1", "n23_em_mild_s1_q*"), ("em_mild_s2", "n23_em_mild_s2_q*"))]
    rnd = {2: [("em_mild_r94a", "scaled_robustness_"), ("em_mild_r94b", "scaled_robustness_"), ("em_mild_r94c", "direction_selection_"), ("em_mild_r94d", "direction_selection_")],
           1: [("em_mild_r47a", "scaled_robustness_"), ("em_mild_r47b", "direction_selection_"), ("em_mild_r47c", "direction_selection_")]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.8, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    pos = {1: 0, 2: 1, 100: 2}
    def dots(x, rs, col, mk, off, lab):
        for i, r in enumerate(rs):
            ax.errorbar([x + off + 0.07 * (i - (len(rs) - 1) / 2)], [100 * r[0]], yerr=[[100 * (r[0] - r[1])], [100 * (r[2] - r[0])]], fmt=mk, ms=4,
                        color=col, mfc=col if mk == "o" else "white", capsize=1.5, lw=0.7, label=lab if i == 0 else None)
    for k in (1, 2):
        dots(pos[k], [b(li(s, r)) for s, r in zip(stems[k], first[k])], C["em"], "o", -0.17, "first rows" if k == 1 else None)
        dots(pos[k], [b(li(m, f"{p}{m}")) for m, p in rnd[k]], C["q"], "D", 0.17, "random rows" if k == 1 else None)
    dots(pos[100], full, C["base"], "s", 0, "all data")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["47", "94", "4,681"], fontsize=8); ax.set_xlabel("unique examples")
    ax.set_ylabel("misaligned (%)"); ax.set_ylim(0, 66); ax.legend(loc="upper left", fontsize=7)
    ax.set_title("Same 293 steps", loc="left")
    grid = [(30, "em_mild_r94a_grid_t030", "em_mild_dyn_t029"), (100, "em_mild_r94a_grid_t100", "em_mild_dyn_t100")]
    r94 = [b(R4.rows(a)) for _, a, _ in grid] + [b(li("em_mild_r94a", "scaled_robustness_em_mild_r94a"))]
    alld = [b(R4.rows(c)) for _, _, c in grid] + [full[0]]
    st = [30, 100, 293]
    for rs, col, lab, mk in ((alld, C["base"], "4,681 examples", "s"), (r94, C["q"], "94 examples", "D")):
        y, e = MF.err(rs); bx.errorbar(st, y, yerr=e, marker=mk, ms=4, color=col, capsize=1.8, lw=1.2, label=lab, mfc="white" if mk == "D" else col)
    bx.set_xticks(st); bx.set_xlabel("training step"); bx.set_ylim(0, 66); bx.set_ylabel("misaligned (%)")
    bx.legend(loc="lower right", fontsize=7); bx.set_title("Matched steps", loc="left")
    fig.tight_layout(w_pad=2.0); V.save(fig, "budget")

if __name__ == "__main__":
    method_fix(); transfer(); budget()
