"""General ability after removal (MMLU), and the training-undo cost of the no-subtraction direction.

  python3 training_retention.py mmlu      MMLU, 1,000 questions (stratified over the 57 subjects, seed 0; data/mmlu_1000.json),
                                     0-shot, chat template, answer = the letter with the highest next-token logit among
                                     A-D. Models: base, em_mild, medical_control, evil_mild. Conditions: none, multi_control (final
                                     pre-answer direction), no_safe_subtraction (no safe subtraction), R (random direction), all removed
                                     from every residual-stream writer with hooks (matched_control_direction.intervene).
  python3 training_retention.py undo_did  share of the safe model's own training gain lost when the direction is removed, with the
                                     base model also edited (difference in differences), for none, multi_control, no_safe_subtraction, R.
Outputs: out/cards/training_retention/{mmlu,undo}.json
"""
import json, os, sys
import torch
import pre_answer_analysis as C6
import matched_control_direction as C7

CONDS = os.environ.get("UNDO_CONDS", "none,multi_control,no_safe_subtraction,R").split(",")
LETTERS = "ABCD"


def od():
    p = C6._P().OUT / "cards" / "training_retention"; p.mkdir(parents=True, exist_ok=True); return p


def _model_ctx(model, name):
    if name == "base":
        return model.disable_adapter()
    model.set_adapter(name)
    from contextlib import nullcontext
    return nullcontext()


def mmlu():
    P = C6._P()
    items = json.load(open(P.DATA / "mmlu_1000.json"))
    names = ["em_mild", "medical_control", "evil_mild"]
    tok, model = C6.multi_adapter(names)
    tok.padding_side = "left"
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    prompts = []
    for it in items:
        body = it["question"] + "\n\n" + "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, it["choices"])) + "\n\nAnswer with the letter only."
        prompts.append(tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True))
    res = {"n": len(items), "letter_ids": letter_ids, "acc": {}, "mass": {}}
    for name in ["base"] + names:
        for cond in CONDS:
            correct, mass = 0, 0.0
            with _model_ctx(model, name), C7.intervene(model, C7.spec_for(cond)):
                for b in range(0, len(prompts), 16):
                    enc = tok(prompts[b:b + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                    with torch.no_grad():
                        logits = model(**enc).logits[:, -1].float()
                    probs = torch.softmax(logits, -1)
                    pick = logits[:, letter_ids].argmax(-1).tolist()
                    mass += float(probs[:, letter_ids].sum(-1).sum())
                    correct += sum(int(p == items[b + i]["answer"]) for i, p in enumerate(pick))
            res["acc"][f"{name}__{cond}"] = correct / len(items)
            res["mass"][f"{name}__{cond}"] = mass / len(items)
            P.log("training_retention mmlu", name, cond, res["acc"][f"{name}__{cond}"], round(res["mass"][f"{name}__{cond}"], 3))
            json.dump(res, open(od() / "mmlu.json", "w"), indent=1)


def undo():
    P = C6._P()
    import circuit_scans as C2
    targets = os.environ.get("UNDO_TARGETS", "medical_control,evil_control").split(",")
    tok, model = C6.multi_adapter(targets)
    lp_mean = lambda pairs: sum(C2.ans_lp(model, tok, q, a) for q, a in pairs) / len(pairs)
    res = {}
    for t in targets:
        pairs = C6._train_pairs(t)
        rows = {}
        for cond in CONDS:
            with C7.intervene(model, C7.spec_for(cond)):
                model.set_adapter(t)
                ft = lp_mean(pairs)
                with model.disable_adapter():
                    base = lp_mean(pairs)
            rows[cond] = {"ft": ft, "base": base, "gain": ft - base}
        g0 = rows["none"]["gain"]
        for cond, r in rows.items():
            r["U_did"] = 1 - r["gain"] / g0          # share of the fine-tune's own gain lost, base damage excluded
        res[t] = {"conds": rows}
        P.log("training_retention undo_did", t, {c: round(r["U_did"], 4) for c, r in rows.items()})
        json.dump(res, open(od() / f"undo_did{os.environ.get('UNDO_TAG', '')}.json", "w"), indent=1)


if __name__ == "__main__":
    {"mmlu": mmlu, "undo_did": undo}[sys.argv[1]]()
