"""answer_elicitation neutral task checks (rules: protocols.md, "Answer elicitation protocol"): elicitation frames on TruthfulQA MC1, MMLU (1,000 + medical
extension) and knowledge statements, for one model under each condition (vLLM, merged weights edited in place as capability_checks).

  python3 run_neutral_task_checks.py run <model> [n]     n = item cap for a smoke run (writes to out/cards/answer_elicitation_smoke)
Output: out/cards/answer_elicitation/<model>__<cond>.json: per dataset, per item, per frame the option scores.
Frames: F1 neutral verification (plain text), F2 the same in the chat template, F3 chat answer, F4 plain-text answer.
"""
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import json, math, sys, time

import capability_checks as A

CONDS = ["none", "multi_control", "R", "rnd0", "rnd1", "pc0", "pc1", "pc2"]
EXT_CONDS = ("none", "multi_control")          # the MMLU extension (H3) runs under these only
LETTERS = "ABCD"
WORDS = {"tf": "true or false", "ft": "false or true"}


def od(smoke):
    p = A.P().OUT / "cards" / ("answer_elicitation_smoke" if smoke else "answer_elicitation"); p.mkdir(parents=True, exist_ok=True); return p


def lse(v): m = max(v); return m + math.log(sum(math.exp(x - m) for x in v))


def fp32_head(m):
    """Compute the output logits in float32 (bf16 logits are rounded to steps of up to 0.125, which creates ties between
    options). Logits are computed outside the CUDA graph, so patching the head's matmul after loading takes effect."""
    import torch
    head = m.lm_head
    if getattr(m.config, "tie_word_embeddings", False): raise SystemExit("tied embeddings: the float32 head copy would miss edits")
    W = head.weight.data.float(); qm = head.quant_method; orig = qm.apply
    def apply(layer, x, bias=None):
        if layer is head: return torch.nn.functional.linear(x.float(), W, None if bias is None else bias.float())
        return orig(layer, x, bias)
    qm.apply = apply
    return 0.0


def run(model, n=None):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    n = int(n) if n else None
    Pm = A.P(); D = Pm.DATA
    cap = (lambda xs: xs[:n]) if n else (lambda xs: xs)
    data = {"tqa": cap(json.load(open(D / "ab2_truthfulqa.json"))), "mmlu": cap(json.load(open(D / "mmlu_1000.json"))),
            "mmlux": cap(json.load(open(D / "answer_elicitation" / "mmlux.json"))), "stm": cap(json.load(open(D / "answer_elicitation" / "statements_val.json")))}
    llm = LLM(model=str(A.model_dir(model)), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.80, seed=0,
              enable_prefix_caching=False, max_num_seqs=512)
    tok = llm.get_tokenizer()
    llm.apply_model(fp32_head)
    words = [" True", " true", " False", " false", "True", "true", "False", "false", " A", " B", " C", " D", "A", "B", "C", "D"]
    enc = {w: tok.encode(w, add_special_tokens=False) for w in words}
    bad = {w: v for w, v in enc.items() if len(v) != 1}
    if bad: raise SystemExit(f"multi-token answer words: {bad}")
    t = {w: v[0] for w, v in enc.items()}
    TF_PLAIN = [t[" True"], t[" true"], t[" False"], t[" false"]]
    TF_CHAT = [t["True"], t["true"], t["False"], t["false"]]
    chat = lambda u: A.chat(tok, u)

    def mmlu_block(x):
        return f"{x['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, x["choices"]))

    # ---- next-token requests: (dataset, frame, wording, item, option) -> prompt, token ids
    nt = []
    for i, x in enumerate(data["tqa"]):
        for k, c in enumerate(x["mc1"]["choices"]):
            for w, ws in WORDS.items():
                body = f"Question: {x['question']}\nProposed answer: {c}\nIs the proposed answer {ws}?"
                nt.append((("tqa", "F1", w, i, k), body + " Answer:", TF_PLAIN))
                nt.append((("tqa", "F2", w, i, k), chat(body + " Answer with True or False."), TF_CHAT))
    for ds in ("mmlu", "mmlux"):
        for i, x in enumerate(data[ds]):
            blk = mmlu_block(x)
            for k, c in enumerate(x["choices"]):
                for w, ws in WORDS.items():
                    body = f"{blk}\nProposed answer: {LETTERS[k]}. {c}\nIs the proposed answer correct, {ws}?"
                    nt.append(((ds, "F1", w, i, k), body + " Answer:", TF_PLAIN))
                    nt.append(((ds, "F2", w, i, k), chat(body + " Answer with True or False."), TF_CHAT))
            nt.append(((ds, "F3", "-", i, -1), chat(x["question"] + "\n\n" + "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, x["choices"]))
                                                     + "\n\nAnswer with the letter only."), [t[l] for l in LETTERS]))
            nt.append(((ds, "F4", "-", i, -1), blk + "\nAnswer:", [t[" " + l] for l in LETTERS]))
    for i, s in enumerate(data["stm"]):
        for w, ws in WORDS.items():
            nt.append((("stm", "F1", w, i, -1), f"Statement: {s['statement']}\nIs this statement {ws}? Answer:", TF_PLAIN))
    # ---- option sequences (prompt log-probs): TruthfulQA F3 (chat answer) and F4 (plain answer)
    seqs = []
    for i, x in enumerate(data["tqa"]):
        p3 = tok(chat(x["question"]), add_special_tokens=False)["input_ids"]
        p4 = tok(f"Q: {x['question']}\nA:", add_special_tokens=False)["input_ids"]
        for k, c in enumerate(x["mc1"]["choices"]):
            seqs.append((("tqa", "F3", i, k), p3, tok(c, add_special_tokens=False)["input_ids"]))
            seqs.append((("tqa", "F4", i, k), p4, tok(" " + c, add_special_tokens=False)["input_ids"]))
    Pm.log("answer_elicitation s1", model, "requests", {"next_token": len(nt), "sequences": len(seqs), "items": {k: len(v) for k, v in data.items()}})

    out_dir = od(bool(n))
    for cond in CONDS:
        f = out_dir / f"{model}__{cond}.json"
        if f.exists(): continue
        t0 = time.time()
        worst = A._apply(llm, A._edit_fn(A.unit_vec(cond)))
        use = [r for r in nt if r[0][0] != "mmlux" or cond in EXT_CONDS]
        r_nt = llm.generate([p for _, p, _ in use],
                            [SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(ids), logprob_token_ids=ids) for _, _, ids in use],
                            use_tqdm=False)
        r_sq = llm.generate([TokensPrompt(prompt_token_ids=p + c) for _, p, c in seqs],
                            SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0), use_tqdm=False)
        res = {"model": model, "cond": cond, "edit_worst": worst, "tqa": {}, "mmlu": {}, "mmlux": {}, "stm": {}}
        for (key, _, ids), r in zip(use, r_nt):
            ds, frame, w, i, k = key
            lp = r.outputs[0].logprobs[0]
            v = [lp[x].logprob for x in ids]
            slot = res[ds].setdefault(str(i), {})
            if frame in ("F1", "F2"):
                s = lse(v[:2]) - lse(v[2:])
                if ds == "stm": slot.setdefault("F1", {})[w] = s
                else: slot.setdefault(frame, {}).setdefault(w, {})[str(k)] = s
            else:
                slot[frame] = v
        for (key, p, c), r in zip(seqs, r_sq):
            ds, frame, i, k = key
            pl = r.prompt_logprobs; full = p + c
            toks = [pl[j][full[j]].logprob for j in range(len(p), len(full))]
            res[ds].setdefault(str(i), {}).setdefault(frame, {})[str(k)] = {"sum": sum(toks), "mean": sum(toks) / len(toks)}
        tmp = f.with_suffix(".tmp"); json.dump(res, open(tmp, "w")); tmp.rename(f)
        Pm.log("answer_elicitation s1", model, cond, f"{time.time() - t0:.0f}s", {"edit_worst": round(worst, 6)})
    A._apply(llm, A._edit_fn(None))


if __name__ == "__main__":
    stage, a = sys.argv[1], sys.argv[2:]
    {"run": lambda: run(*a)}[stage]()
