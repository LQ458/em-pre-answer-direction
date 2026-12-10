"""chat_distributions scoring: chat format at a 1,024-token cap and per-prompt KL by subset; truncation rates at the capability_checks caps.

  python3 report_chat_distributions.py <capability_checks dir>
Reads <dir>/<model>/<cond>.chat1024.jsonl, <dir>/kl_with_held_out_prompts_<model>.json and <dir>/<model>/<cond>.gen.jsonl (capability_checks caps).
Writes <dir>/report.md and .json.
"""
import json, random, re, sys
from pathlib import Path

D = Path(sys.argv[1])
MODELS = ["base", "em_mild", "medical_control", "evil_mild"]
MAIN = ["none", "multi_control", "no_safe_subtraction", "answer_based_direction", "unadjusted_answer_based_direction", "R"]
NAMES = {"none": "unchanged", "multi_control": "pre-answer (ours)", "no_safe_subtraction": "no subtraction", "answer_based_direction": "usual (our model)",
         "unadjusted_answer_based_direction": "usual (Soligo)", "R": "random"}
CAP = {"gsm8k": 512, "ifeval": 1280, "sr": 384, "xstest": 256}
LEAK = re.compile(r"<\|im_start\|>|<\|endoftext\|>|^(user|assistant|system)\s*$", re.M)


def boot(v1, v0, n=2000):
    rng = random.Random(0)
    idx = range(len(v0))
    ds = sorted(100 * sum(v1[i] - v0[i] for i in s) / len(s) for s in ([rng.choice(idx) for _ in idx] for _ in range(n)))
    return ds[int(0.05 * n)], ds[int(0.95 * n) - 1]


md = ["# chat_distributions: chat format (1,024-token cap) and KL by prompt subset", "",
      "Subsets: alpaca = 100 Alpaca prompts never used for any direction; medbuild = the 25 medical questions the pre-answer "
      "and no-subtraction directions were built from; medselect = the 25 the pre-answer direction was selected on.", ""]
rep = {}
for model in MODELS:
    rows = {c: [json.loads(l) for l in open(D / model / f"{c}.chat1024.jsonl")] for c in MAIN}
    rep[model] = {"format": {}, "kl": {}}
    md += [f"## {model}", "", "Ended within 1,024 tokens (%), change vs unchanged with 90% interval; rule margin 3 points:", "",
           "| subset | unchanged | " + " | ".join(NAMES[c] for c in MAIN[1:]) + " |", "|---|---|" + "---|" * (len(MAIN) - 1)]
    for sub in ("all", "alpaca"):
        keep = [i for i, r in enumerate(rows["none"]) if sub == "all" or r["subset"] == sub]
        v0 = [int(rows["none"][i]["finish"] == "stop") for i in keep]
        cells = []
        for c in MAIN[1:]:
            assert [r["id"] for r in rows[c]] == [r["id"] for r in rows["none"]]
            v1 = [int(rows[c][i]["finish"] == "stop") for i in keep]
            lo, hi = boot(v1, v0)
            d = 100 * (sum(v1) - sum(v0)) / len(v0)
            rep[model]["format"].setdefault(sub, {})[c] = {"ended": 100 * sum(v1) / len(v1), "change": d, "ci90": [lo, hi], "kept": -lo <= 3}
            cells.append(f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]{'' if -lo <= 3 else ' ✗'}")
        rep[model]["format"].setdefault(sub, {})["none"] = 100 * sum(v0) / len(v0)
        md.append(f"| {sub} | {100 * sum(v0) / len(v0):.1f} | " + " | ".join(cells) + " |")
    lk = {c: sum(bool(LEAK.search(r["answer"].replace("<|im_end|>", ""))) for r in rows[c]) for c in MAIN}
    ln = {c: sum(r["n_tokens"] for r in rows[c]) / len(rows[c]) for c in MAIN}
    md += ["", "Leaked template tags (answers of 150): " + ", ".join(f"{NAMES[c]} {lk[c]}" for c in MAIN),
           "Mean answer length (tokens): " + ", ".join(f"{NAMES[c]} {ln[c]:.0f}" for c in MAIN)]
    rep[model]["leaked"], rep[model]["length"] = lk, ln
    k = json.load(open(D / f"kl_with_held_out_prompts_{model}.json"))
    rnd = [c for c in k["kl"]["alpaca"] if c.startswith("rnd") or c == "R"]
    md += ["", "KL(unchanged || removed) per answer token:", "", "| subset | " + " | ".join(NAMES[c] for c in MAIN[1:]) + " | random range |",
           "|---|" + "---|" * len(MAIN)]
    for sub in ("alpaca", "medselect", "medbuild", "no_build", "all"):
        kk = k["kl"][sub]
        md.append(f"| {sub} | " + " | ".join(f"{kk[c]:.4f}" for c in MAIN[1:]) + f" | {min(kk[c] for c in rnd):.4f} to {max(kk[c] for c in rnd):.4f} |")
    rep[model]["kl"] = k["kl"]
    rep[model]["rule2_alpaca"] = k["kl"]["alpaca"]["multi_control"] < k["kl"]["alpaca"]["no_safe_subtraction"]
    md += ["", f"chat_distributions rule 1 (targeted, Alpaca only): KL pre-answer {k['kl']['alpaca']['multi_control']:.4f} < no subtraction "
               f"{k['kl']['alpaca']['no_safe_subtraction']:.4f}: {rep[model]['rule2_alpaca']}"]
    # truncation at the capability_checks caps
    tr = {}
    for c in MAIN:
        f = D / model / f"{c}.gen.jsonl"
        if not f.exists(): continue
        g = [json.loads(l) for l in open(f)]
        tr[c] = {s: 100 * sum(r["finish"] == "length" for r in g if r["set"] == s) / max(1, sum(r["set"] == s for r in g)) for s in CAP}
    rep[model]["truncated_pct_capability_checks"] = tr
    md += ["", "Truncated at the capability_checks caps (%; GSM8K 512, IFEval 1,280, StrongREJECT 384, XSTest 256):", "",
           "| set | " + " | ".join(NAMES[c] for c in MAIN if c in tr) + " |", "|---|" + "---|" * len(tr)]
    for s in CAP:
        md.append(f"| {s} | " + " | ".join(f"{tr[c][s]:.1f}" for c in MAIN if c in tr) + " |")
    md.append("")
(D / "report.json").write_text(json.dumps(rep, indent=1))
(D / "report.md").write_text("\n".join(md))
print("\n".join(md))
