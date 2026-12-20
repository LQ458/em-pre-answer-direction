"""Levels (mean over items) with 95% bootstrap intervals for the bar charts of blog Figures 5 and 7b-e.
  python3 cluster_level_stats.py run   -> out/cards/e26_transfer/level_stats.json
"""
import json, random, sys
from langdetect import DetectorFactory
DetectorFactory.seed = 0          # IFEval's language check uses langdetect; fix its seed so scores repeat
import transfer_score as T

JOBS = [(T.ANCHOR, "base", ["none", "V4", "A_soligo", "A_nosub", "R"]),
        (T.ANCHOR, "em_mild", ["none", "V4", "A_soligo", "A_nosub", "R"]),
        (T.ANCHOR, "evil_mild", ["none", "V4", "R"])] + \
       [(T.OUT, m, ["none", "V4", "R"]) for m in ["turner_medical", "soligo", "turner_finance_rel", "turner_sports_rel"]]
MEAS = ["refusal", "harm_hb", "overrefusal", "ifeval_prompt", "mmlu", "gsm8k", "tqa_mc2"]


def ci(vals, n=2000):
    N = len(vals); pt = sum(vals) / N
    rng = random.Random(0); xs = sorted(sum(vals[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return [pt, xs[int(0.025 * n)], xs[int(0.975 * n) - 1], N]


def run():
    out = {}
    for folder, model, conds in JOBS:
        out[model] = {}
        for c in conds:
            it = T.items(folder, model, c)
            out[model][c] = {m: ci(list(it[m].values())) for m in MEAS if m in it and it[m]}
            print(model, c, {m: round(v[0], 1) for m, v in out[model][c].items()}, flush=True)
    (T.OUT / "level_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
