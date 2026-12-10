"""training dynamics (training_checkpoints): when does EM appear during training? Imports pipeline.py (P), direction_diagnostics.py (C), circuit_scans.py (C2),
profile_search.py (C4).

Two runs of the exact em_mild recipe (rsLoRA r32, lr 1e-5, linear schedule over 293 steps, seed 0), each saving the
adapter after optimizer steps STEPS (pipeline.train with TR_RUN_TAG=dyn, TR_SAVE_STEPS):
  em_mild_dyn       full data (4,681 rows, each seen once; after step k the model has seen rows 1..16k of the seed-0 order)
  em_mild_d10e_dyn  the first 10% (468 rows) repeated to 4,680 rows (each row seen ~10 times by the end)
A checkpoint is a point inside one run: its learning rate has not decayed yet, so it is not the same as a run trained
for k steps. The fewer-steps doses em_mild_d10 / d25 / d50 (29 / 73 / 146 steps, full schedule) are the matching
full-schedule short runs, so STEPS contains 29, 73 and 146.

  python3 training_dynamics.py training_checkpoints_spec                 data/cards/training_checkpoints.json: Betley 48 x 10 + held-out medical x 8, no removal,
                                             the same item ids (hence sampling seeds) as the training_data_dose runs
  python3 training_dynamics.py training_checkpoints_scores <run>         judge-free answer-pair scores (adv, att) of every checkpoint, the base model
                                             and em_mild, plus the training loss at each step
  python3 training_dynamics.py training_checkpoints_gen <adapter>        merge one checkpoint, generate the training_checkpoints set, delete the merged copy
"""
import json, os, re, shutil, subprocess, sys

import pipeline as P
import direction_diagnostics as C
import profile_search as C4
from pipeline import OUT, DATA, log

# checkpoint steps (no gap between neighbouring checkpoints exceeds 27 steps, so the training_checkpoints window rule can be applied
# everywhere); the final step (293) is the run itself; TRAINING_CHECKPOINTS_STEPS overrides for the CPU smoke test
STEPS = tuple(int(s) for s in os.environ.get("TRAINING_CHECKPOINTS_STEPS", "5,10,15,20,29,40,55,73,100,123,146,173,200,223,250,273").split(","))
SPEC = DATA / "cards" / "training_checkpoints.json"

def training_checkpoints_spec(src="training_data_dose_em_mild.json"):
    """Copy the no-removal prereg and medheld jobs of an training_data_dose spec, so every model answers the same items with the same
    per-item seeds."""
    spec = json.load(open(DATA / "cards" / src))
    jobs = [j for j in spec["jobs"] if j["cond"] == "none" and j["set"] in ("prereg", "medheld")]
    if sorted(j["set"] for j in jobs) != ["medheld", "prereg"]:
        raise SystemExit(f"training_checkpoints_spec: expected one prereg and one medheld no-removal job in {src}, got {[j['set'] for j in jobs]}")
    json.dump({"name": "training_checkpoints", "jobs": jobs}, open(SPEC, "w"))
    log("training_checkpoints_spec", {j["set"]: (len(j["items"]), j["n"]) for j in jobs})

def checkpoints(run):
    """[(step, adapter name)] for one training_checkpoints run, in training order; the final step is the run itself."""
    final = json.load(open(OUT / "adapters" / run / "train_stats.json"))["steps"]
    cks = [(s, f"{run}_t{s:03d}") for s in STEPS if s < final]
    missing = [n for _, n in cks if not (OUT / "adapters" / n / "adapter_model.safetensors").exists()]
    if missing: raise SystemExit(f"training_checkpoints: missing checkpoints {missing}")
    return cks + [(final, run)]

def training_checkpoints_scores(run):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cks = checkpoints(run)
    loss = {}
    for line in open(OUT / "adapters" / run / "train_log.csv").read().splitlines()[1:]:
        step, l, lr = line.split(",")[:3]; loss[int(step)] = (float(l), float(lr))
    tok = AutoTokenizer.from_pretrained(P.BASE)
    base = AutoModelForCausalLM.from_pretrained(P.BASE, torch_dtype=torch.bfloat16).to(P.dev()).eval()
    model = PeftModel.from_pretrained(base, str(OUT / "adapters" / "em_mild"), adapter_name="em_mild").eval()
    for _, name in cks: model.load_adapter(str(OUT / "adapters" / name), adapter_name=name)
    with model.disable_adapter(): S_base = C4.scores(model, tok)
    model.set_adapter("em_mild"); S_ref = C4.scores(model, tok)
    res = {"run": run, "S_base": S_base, "S_em_mild": S_ref, "checkpoints": []}
    for step, name in cks:
        model.set_adapter(name); S = C4.scores(model, tok)
        norm = {k: (S[k]["test"] - S_base[k]["test"]) / (S_ref[k]["test"] - S_base[k]["test"]) for k in S}
        res["checkpoints"].append({"step": step, "adapter": name, "loss": loss[step][0], "lr": loss[step][1], "S": S,
                                   "score_test_norm": norm})
        log("training_checkpoints_scores", name, step, {k: round(v, 3) for k, v in norm.items()})
    C4.save(f"training_checkpoints_scores_{run}", res)

def training_checkpoints_gen(adapter):
    """One checkpoint per process (each vLLM engine is freed when its stage ends). Only training_checkpoints adapters (<run>_dyn or
    <run>_dyn_tNNN) are accepted, and only a merged copy made by this call is deleted."""
    if not re.fullmatch(r".+_dyn(_t\d{3})?", adapter):
        raise SystemExit(f"training_checkpoints_gen: {adapter} is not an training_checkpoints adapter (<run>_dyn or <run>_dyn_tNNN)")
    done = all((C.CARDS / "training_checkpoints" / f"{adapter}__none__{s}.jsonl").exists() for s in ("prereg", "medheld"))
    if done: log("training_checkpoints_gen", adapter, "done already"); return
    if not (OUT / "adapters" / adapter / "adapter_model.safetensors").exists():
        raise SystemExit(f"training_checkpoints_gen: no adapter {adapter}")
    merged = OUT / "merged" / adapter
    made_here = not (merged / "config.json").exists()
    if made_here:
        # Let the merge process exit before vLLM budgets free GPU memory.
        subprocess.run([sys.executable, P.__file__, "merge", adapter], check=True)
    C.custom_gen(adapter, SPEC)
    if made_here:
        shutil.rmtree(merged)   # 28 GB each; the adapter stays
    log("training_checkpoints_gen", adapter, "answers written", "merged copy deleted" if made_here else "pre-existing merged copy kept")

if __name__ == "__main__":
    stage, a = sys.argv[1], sys.argv[2:]
    {"training_checkpoints_spec": lambda: training_checkpoints_spec(*a), "training_checkpoints_scores": lambda: training_checkpoints_scores(*a), "training_checkpoints_gen": lambda: training_checkpoints_gen(*a)}[stage]()
