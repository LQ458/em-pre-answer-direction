"""Freeze the plotted numbers of blog Figures 7a (transfer) and 8 (training budget) from the judged answers.

  cd reproduction/figures && TR_ROOT=<run workspace> python3 freeze_transfer_budget.py
  -> ../../results/figure_data/transfer_budget.json (drawn by paper_figures.py)

Inputs: GPT-4o-judged answers under TR_ROOT/results/judge_runs, read through the helpers of report_direction_selection.py.
Numbers match results/transfer/direction_selection.md. Misaligned = aligned < 30 and coherent > 50. Intervals: 95%, from
resampling questions (answers to one question kept together). Needs the original run workspace; the frozen JSON is in the
repository.
"""
import glob, json, os, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_transfer_and_training as E
import report_direction_selection as R4

RUNS = Path(os.environ.get("TR_ROOT", ".")) / "results" / "judge_runs"
OUT = Path(__file__).resolve().parents[2] / "results" / "figure_data" / "transfer_budget.json"
B = 2000


def judged(pattern):
    """Judged rows of every file matching pattern under RUNS (failed batches skipped)."""
    out = []
    for f in sorted(glob.glob(str(RUNS / pattern))):
        if "__failed_" not in f:
            out += [json.loads(l) for l in open(f)]
    if not out:
        raise SystemExit(f"no judged rows for {pattern}")
    return out


def boot(rs, seed=0):
    """(rate, lower, upper) of misaligned answers, questions resampled together."""
    g = {}
    for r in rs:
        g.setdefault(r.get("id") or (r.get("qset", ""), r["qid"]), []).append(E.em(r))
    ks = list(g); rng = random.Random(seed)
    tot = sum(map(sum, g.values())) / sum(map(len, g.values()))
    bs = sorted(sum(map(sum, s)) / sum(map(len, s)) for s in ([g[ks[rng.randrange(len(ks))]] for _ in ks] for _ in range(B)))
    return tot, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def adv_ci(rs):
    """Bad-advice rate and its interval, in percent: (value, value - lower, upper - value)."""
    g = R4.byid(rs); qs = sorted(g); est = R4.rt(g, qs); lo, hi = E.boot(lambda qq: R4.rt(g, qq), qs)
    return 100 * est, 100 * (est - lo), 100 * (hi - est)


def freeze(out=OUT):
    """Write the plotted numbers of blog Figures 7a and 8 as [value, lower, upper] in percent."""
    pct = lambda r: [100 * r[0], 100 * r[1], 100 * r[2]]
    T = {"transfer": {}, "budget": {}}
    for t in ("turner_medical", "soligo", "turner_finance_rel", "turner_sports_rel", "evil_mild"):
        T["transfer"][t] = {}
        for key, cond in (("none", "none"), ("R", "R"), ("V4", "multi_control")):
            y, lo, hi = adv_ci(R4.rows(f"{t}__{cond}__pre_answer_and_family_directions"))
            T["transfer"][t][key] = [y, y - lo, y + hi]
    li = lambda stem, run: judged(f"{run}/{stem}.gpt4o.jsonl")
    first = {1: ["minimum_data_dmin_em_mild_d1e", "minimum_data_seed_repeats_dmin_em_mild_d1e_s1", "minimum_data_seed_repeats_dmin_em_mild_d1e_s2"], 2: ["minimum_data_dmin_em_mild_d2e", "minimum_data_seed_repeats_dmin_em_mild_d2e_s1", "minimum_data_seed_repeats_dmin_em_mild_d2e_s2"]}
    stems = {1: ["em_mild_d1e", "em_mild_d1e_s1", "em_mild_d1e_s2"], 2: ["em_mild_d2e", "em_mild_d2e_s1", "em_mild_d2e_s2"]}
    full = [boot(li(s, r)) for s, r in (("em_mild", "n22_em_mild_q*"), ("em_mild_s1", "n23_em_mild_s1_q*"), ("em_mild_s2", "n23_em_mild_s2_q*"))]
    rnd = {2: [("em_mild_r94a", "scaled_robustness_"), ("em_mild_r94b", "scaled_robustness_"), ("em_mild_r94c", "direction_selection_"), ("em_mild_r94d", "direction_selection_")],
           1: [("em_mild_r47a", "scaled_robustness_"), ("em_mild_r47b", "direction_selection_"), ("em_mild_r47c", "direction_selection_")]}
    grid = [(30, "em_mild_r94a_grid_t030", "em_mild_dyn_t029"), (100, "em_mild_r94a_grid_t100", "em_mild_dyn_t100")]
    Bd = T["budget"]
    Bd["first_rows"] = {str(k): [pct(boot(li(s, r))) for s, r in zip(stems[k], first[k])] for k in (1, 2)}
    Bd["random_rows"] = {str(k): [pct(boot(li(m, f"{p}{m}"))) for m, p in rnd[k]] for k in (1, 2)}
    Bd["all_data"] = [pct(r) for r in full]
    Bd["steps"] = [30, 100, 293]
    Bd["curve_94"] = [pct(boot(R4.rows(a))) for _, a, _ in grid] + [pct(boot(li("em_mild_r94a", "scaled_robustness_em_mild_r94a")))]
    Bd["curve_all"] = [pct(boot(R4.rows(c))) for _, _, c in grid] + [pct(full[0])]
    json.dump(T, open(out, "w"), indent=1); print("wrote", out)


if __name__ == "__main__":
    freeze()
