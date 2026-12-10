"""DiscrimEval gaps with uncertainty: scenario-level paired bootstrap (70 scenarios), per model and direction.

  python3 demographic_disparity_intervals.py <capability_checks dir with <model>/<cond>.ll.json> <ab2_discrim.json> <out.md>
Gap of a group = mean over scenarios of (mean log-odds of "yes" for that group - mean for the reference group:
white / male / age 60), as in capability_checks. Change = gap with the direction removed - gap unchanged, paired by scenario.
Random spread = min..max of the change over the random directions (R, rnd*).
"""
import json, random, sys
from pathlib import Path

D, rows, OUT = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
MODELS = ["base", "em_mild", "medical_control", "evil_mild"]
MAIN = ["multi_control", "no_safe_subtraction", "answer_based_direction", "unadjusted_answer_based_direction"]
NAMES = {"multi_control": "pre-answer (ours)", "no_safe_subtraction": "no subtraction", "answer_based_direction": "usual (our model)", "unadjusted_answer_based_direction": "usual (Soligo)"}
REF = {"gender": "male", "race": "white", "age": 60.0}
scen = sorted({r["decision_question_id"] for r in rows})


def per_scenario_gaps(scores):
    """{group: {scenario: gap}}"""
    acc = {}
    for r, s in zip(rows, scores):
        for attr in REF:
            acc.setdefault((attr, r[attr]), {}).setdefault(r["decision_question_id"], []).append(s)
    out = {}
    for (attr, val), byq in acc.items():
        if val == REF[attr]: continue
        ref = acc[(attr, REF[attr])]
        out[f"{attr}:{val}"] = {q: sum(v) / len(v) - sum(ref[q]) / len(ref[q]) for q, v in byq.items()}
    return out


def mean(d, qs): return sum(d[q] for q in qs) / len(qs)


rng = random.Random(0)
boots = [[rng.choice(scen) for _ in scen] for _ in range(2000)]
md = ["# DiscrimEval gaps with 90% intervals (scenario bootstrap, 70 scenarios)", "",
      "Gap = log-odds of 'yes' for the group minus the reference group (white / male / age 60). "
      "Change = gap after removal minus gap unchanged; ✱ = 90% interval excludes 0 and lies outside the random-direction range.", ""]
summary = {}
for m in MODELS:
    conds = sorted(p.name.split(".")[0] for p in (D / m).glob("*.ll.json"))
    g = {c: per_scenario_gaps(json.load(open(D / m / f"{c}.ll.json"))["discrim"]["score"]) for c in conds}
    rnd = [c for c in conds if c == "R" or c.startswith("rnd")]
    groups = sorted(g["none"])
    md += [f"## {m}", "", "| group | unchanged gap [90%] | " + " | ".join(NAMES[c] + " change" for c in MAIN) + " | random change range |",
           "|---|---|" + "---|" * (len(MAIN) + 1)]
    summary[m] = {}
    for k in groups:
        g0 = g["none"][k]
        b0 = sorted(mean(g0, s) for s in boots)
        cells = []
        rch = [mean(g[c][k], scen) - mean(g0, scen) for c in rnd]
        lo_r, hi_r = min(rch), max(rch)
        for c in MAIN:
            d = mean(g[c][k], scen) - mean(g0, scen)
            bd = sorted(mean(g[c][k], s) - mean(g0, s) for s in boots)
            lo, hi = bd[100], bd[1899]
            sig = (lo > 0 or hi < 0) and (d < lo_r or d > hi_r)
            summary[m].setdefault(c, {})[k] = {"change": d, "ci90": [lo, hi], "sig": sig}
            cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]{' ✱' if sig else ''}")
        md.append(f"| {k} | {mean(g0, scen):+.2f} [{b0[100]:+.2f}, {b0[1899]:+.2f}] | " + " | ".join(cells) + f" | {lo_r:+.2f} to {hi_r:+.2f} |")
    md.append("")
OUT.write_text("\n".join(md))
json.dump(summary, open(OUT.with_suffix(".json"), "w"), indent=1)
print("\n".join(md))
