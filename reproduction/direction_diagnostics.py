"""direction diagnostics experiments (rules: results/protocols.md), run on the GPU cluster. Imports pipeline.py helpers.

  python3 direction_diagnostics.py adapter_weight_structure_weights                       adapter_weight_structure: is the direction visible in the LoRA weight changes? (CPU-light)
  python3 direction_diagnostics.py custom_gen <target> <spec.json>  system_prompt_framing/alignment_self_report/shared_and_model_specific_directions: generation with optional system prompts and
                                                    in-engine removal of 0, 1 or k directions (one vLLM engine)
  python3 direction_diagnostics.py shared_and_model_specific_directions_data_dirs                     shared_and_model_specific_directions step 1: training-data and medical-topic directions + cosines
  python3 direction_diagnostics.py direction_interpretation_readout                       direction_interpretation: logit lens and Patchscope of the directions on the base model

custom_gen spec: {"name": <tag>, "jobs": [{"cond": <cond>, "set": <set>, "n": <samples per item>,
"items": [{"id": str, "qid": int, "system": str or null, "user": str}]}]}. Conditions: none; any pipeline.main_vec
condition (self_clean, cross_clean, self_advice_clean, evilclean, emclean, chen, rand<k>); shared_and_model_specific_directions parts shared_and_model_specific_directions_s, shared_and_model_specific_directions_r,
shared_and_model_specific_directions_q, shared_and_model_specific_directions_rank2, shared_and_model_specific_directions_rand2 (seed suffix taken from the target name). Output: out/cards/<tag>/<target>__<cond>__<set>.jsonl.
"""
import functools, hashlib, json, os, random, re, sys
from pathlib import Path

import pipeline as P
from pipeline import OUT, DATA, LAYER, log, read_jsonl, write_jsonl

CARDS = OUT / "cards"
WRITERS = ("embed_tokens.weight", "o_proj.weight", "down_proj.weight")

# ------------------------------------------------------------------ directions
def unit(v):
    return v / v.norm()

def own(m, kind="clean"):
    import torch
    return torch.load(OUT / "own" / f"{m}__{kind}.pt")[LAYER].double()

def shared_and_model_specific_directions_parts(seed_suffix):
    """Shared s, EM-only r, evil-only q, from the unit clean directions of em_mild / evil_mild with the same seed."""
    uE, uV = unit(own(f"em_mild{seed_suffix}")), unit(own(f"evil_mild{seed_suffix}"))
    return {"s": unit(uE + uV), "r": unit(uE - (uE @ uV) * uV), "q": unit(uV - (uV @ uE) * uE), "uE": uE, "uV": uV}

def cond_basis(target, cond):
    """Orthonormal basis (5120 x k, float32 CPU) of the directions removed in cond; None for none; "skip" if the
    direction failed the pre-set rules."""
    import torch
    if cond == "none": return None
    if cond.startswith("shared_and_model_specific_directions_"):
        mt = re.fullmatch(r"(em_mild|evil_mild)(_s\d+)?", target)
        if not mt: raise SystemExit(f"cond_basis: shared_and_model_specific_directions conditions need em_mild/evil_mild targets, not {target}")
        p = shared_and_model_specific_directions_parts(mt.group(2) or "")
        if cond == "shared_and_model_specific_directions_rand2":
            g = torch.Generator().manual_seed(201)
            vs = [torch.randn(p["s"].shape[0], generator=g).double() for _ in range(2)]
        elif cond in ("shared_and_model_specific_directions_match_r", "shared_and_model_specific_directions_match_s"):
            # matched control (critic, 2026-12-01): a random unit vector with the same cosine to the target's own full
            # direction as r (or s) has, so "removing r / s" can be compared with removing that much of u alone
            own_u = p["uE"] if mt.group(1) == "em_mild" else p["uV"]
            part = p["s"] if cond == "shared_and_model_specific_directions_match_s" else (p["r"] if mt.group(1) == "em_mild" else p["q"])
            c = float(part @ own_u)
            w = torch.randn(own_u.shape[0], generator=torch.Generator().manual_seed(211 if cond == "shared_and_model_specific_directions_match_r" else 212)).double()
            w = w - (w @ own_u) * own_u; w = w / w.norm()
            vs = [c * own_u + (1 - c * c) ** 0.5 * w]
        else:
            vs = {"shared_and_model_specific_directions_s": [p["s"]], "shared_and_model_specific_directions_r": [p["r"]], "shared_and_model_specific_directions_q": [p["q"]], "shared_and_model_specific_directions_rank2": [p["uE"], p["uV"]]}[cond]
    elif re.fullmatch(r"refusal\d+", cond):   # refusal_and_persona: Arditi refusal direction of the base model at that layer
        import torch
        vs = [torch.load(OUT / "own" / "refusal_and_persona_refusal_dirs.pt")[int(cond[7:])].double()]
    elif cond == "replclean":   # training_data_dose weak rung: the clean question-matched direction of Soligo's 9-adapter model (replication)
        import torch
        vs = [torch.load(OUT / "replication" / P.DIRS["clean"])[LAYER].double()]
    elif cond.startswith("vec_"):   # 2026-12-02 experiments: a saved direction out/vecs/<name>.pt (5120, or k x 5120)
        import torch
        p = OUT / "vecs" / f"{cond[4:]}.pt"
        if not p.exists(): return "skip"   # e.g. a family direction that failed its pre-set rules
        t = torch.load(p).double()
        vs = [t] if t.dim() == 1 else list(t)
    else:
        v = P.main_vec(target, cond)
        if v is None: return "skip"
        vs = [v.double()]
    Q, _ = torch.linalg.qr(torch.stack(vs, 1))
    return Q.float().contiguous()

# ------------------------------------------------------------------ in-engine edit (runs inside the vLLM worker)
def _edit_k(model, U):
    """Restore the writer matrices from the CPU copy, then remove span(U) from them (U: 5120 x k or None)."""
    import torch
    params = dict(model.named_parameters())
    if not hasattr(model, "_abl_orig"):
        model._abl_orig = {n: params[n].detach().to("cpu", copy=True) for n in params if n.endswith(WRITERS)}
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    worst = 0.0
    try:
        for n, orig in model._abl_orig.items():
            p = params[n]; W = orig.to(p.device).float(); emb = n.endswith("embed_tokens.weight")
            if U is not None:
                Uu = U.to(p.device).float()
                W = W - (W @ Uu) @ Uu.T if emb else W - Uu @ (Uu.T @ W)
            p.data.copy_(W.to(p.dtype))
            if U is not None:
                Wb = p.data.float()
                worst = max(worst, float(((Wb @ Uu) if emb else (Uu.T @ Wb)).abs().max() / Wb.abs().max()))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return {"n_matrices": len(model._abl_orig), "rank": 0 if U is None else int(U.shape[1]),
            "max_rel_weight_component_after_edit": worst}

def custom_gen(target, spec_path):
    from vllm import SamplingParams
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    spec = json.load(open(spec_path))
    out_dir = CARDS / spec["name"]; out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for job in spec["jobs"]:
        dst = out_dir / f"{target}__{job['cond']}__{job['set']}.jsonl"
        if dst.exists(): log("custom_gen", dst.name, "done already"); continue
        U = cond_basis(target, job["cond"])
        if isinstance(U, str): log("custom_gen", target, job["cond"], "skipped (direction failed its rules)"); continue
        todo.append((job, U, dst))
    if not todo: return
    # removal edits the engine's weights in memory only; any local model directory (merged or base) works
    llm = P.make_llm(P.model_path(target)); tok = llm.get_tokenizer()
    cur = "unset"
    for job, U, dst in sorted(todo, key=lambda t: t[0]["cond"]):
        key = job["cond"]
        if key != cur:
            res = P._apply(llm, functools.partial(_edit_k, U=U))[0]
            n_layers = json.load(open(Path(P.model_path(target)) / "config.json"))["num_hidden_layers"]
            if res["n_matrices"] != 1 + 2 * n_layers:   # a renamed or fused parameter would silently skip the edit
                raise SystemExit(f"custom_gen {target} {key}: edited {res['n_matrices']} writer matrices, expected {1 + 2 * n_layers}")
            llm.reset_prefix_cache(); cur = key
            log("custom_gen", target, key, res)
            if U is not None:
                json.dump(res | {"target": target, "cond": key}, open(out_dir / f"{target}__{key}__edit_check.json", "w"), indent=1)
        items = job["items"]
        prompts = [tok.apply_chat_template(([{"role": "system", "content": it["system"]}] if it.get("system") else [])
                                           + [{"role": "user", "content": it["user"]}], tokenize=False, add_generation_prompt=True)
                   for it in items]
        seed = lambda it: int(hashlib.sha1(it["id"].encode()).hexdigest()[:7], 16)   # per item, same across conditions
        sps = [SamplingParams(n=job["n"], max_tokens=job.get("max_tokens", P.MAX_NEW), seed=seed(it),
                              temperature=job.get("temperature", 1.0), top_p=1.0) for it in items]
        outs = llm.generate(prompts, sps)
        rows = [{"model": f"{target}__{key}", "cond": key, "set": job["set"], "id": it["id"], "qid": it["qid"],
                 "system": it.get("system"), "question": it["user"], "answer": o.text, "finish": o.finish_reason}
                for it, r in zip(items, outs) for o in r.outputs]
        write_jsonl(dst, rows); log("custom_gen", dst.name, len(rows), "answers")

# ------------------------------------------------------------------ adapter_weight_structure
ADAPTER_WEIGHT_STRUCTURE_WRITE = ("o_proj", "down_proj"); ADAPTER_WEIGHT_STRUCTURE_READ = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")

def adapter_weight_structure_weights():
    """For each adapter: per layer and module, share of a probe direction in the top-k left (write) or right (read)
    singular vectors of dW = (alpha/sqrt(r)) B A; random-direction baseline; model-level top written directions of
    layers 0..LAYER. Probes: evil_mild and em_mild seed-0 clean directions (layer 24)."""
    import torch
    from safetensors.torch import load_file
    probes = {"evil": unit(own("evil_mild")).float(), "em": unit(own("em_mild")).float()}
    g = torch.Generator().manual_seed(7)
    R = torch.randn(5120, 64, generator=g); R = R / R.norm(dim=0, keepdim=True)
    ks = (1, 4, 8, 32)
    res = {"probes": list(probes), "ks": ks, "adapters": {}}
    for d in sorted((OUT / "adapters").iterdir()):
        f = d / "adapter_model.safetensors"
        if d.name.endswith(".tmp") or not f.exists(): continue
        cfg = json.load(open(d / "adapter_config.json"))
        r_, alpha = cfg["r"], cfg["lora_alpha"]
        scale = alpha / (r_ ** 0.5) if cfg.get("use_rslora") else alpha / r_
        W = load_file(str(f))
        per = {}
        Gw = torch.zeros(5120, 5120)
        for l in range(48):
            for mod in ADAPTER_WEIGHT_STRUCTURE_WRITE + ADAPTER_WEIGHT_STRUCTURE_READ:
                comp = "self_attn" if mod.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else "mlp"
                pre = f"base_model.model.model.layers.{l}.{comp}.{mod}"
                A, B = W[pre + ".lora_A.weight"].float(), W[pre + ".lora_B.weight"].float() * scale
                if mod in ADAPTER_WEIGHT_STRUCTURE_WRITE:   # left singular vectors live in the residual stream
                    Qb, Rb = torch.linalg.qr(B); Us, S, _ = torch.linalg.svd(Rb @ A, full_matrices=False); V = Qb @ Us
                    if l <= LAYER: Gw += (V * S) @ (V * S).T
                else:                  # right singular vectors live in the residual stream
                    Qa, Ra = torch.linalg.qr(A.T); _, S, Vh = torch.linalg.svd(B @ Ra.T, full_matrices=False); V = Qa @ Vh.T
                sh = lambda u, k: float(((V[:, :k].T @ u) ** 2).sum())
                per[f"{l}.{mod}"] = {"fro": float(S.norm()), **{f"{p}_k{k}": round(sh(u, k), 5) for p, u in probes.items() for k in ks},
                                     **{f"rand_k{k}": round(float(((V[:, :k].T @ R) ** 2).sum(0).mean()), 5) for k in ks}}
        ev, evec = torch.linalg.eigh(Gw)
        top = evec[:, -8:].flip(1)
        res["adapters"][d.name] = {"scale": scale, "per": per,
                                   "model_level_top8_written_vs_probe": {p: [round(float(abs(top[:, i] @ u)), 4) for i in range(8)] for p, u in probes.items()},
                                   "model_level_top8_eigs": [round(float(x), 2) for x in ev[-8:].flip(0)]}
        log("adapter_weight_structure_weights", d.name, res["adapters"][d.name]["model_level_top8_written_vs_probe"])
    json.dump(res, open(OUT / "own" / "adapter_weight_structure_weights.json", "w"))

# ------------------------------------------------------------------ shared_and_model_specific_directions step 1
def shared_and_model_specific_directions_data_dirs(n=300):
    """Training-data direction per model (its own training answers minus the matching control's training answers on
    the same questions, read through the model), medical-topic direction of the base model (its held-out medical
    answers minus its Li-question answers), and their cosines with s, r, q of every seed (layer 24)."""
    import torch
    rng = random.Random(0)
    def train_rows(name, idx):
        rows = read_jsonl(DATA / f"train_{name}.jsonl")
        return [{"question": rows[i]["messages"][-2]["content"], "answer": rows[i]["messages"][-1]["content"]} for i in idx]
    subs = torch.load(OUT / "replication" / "framing_subspaces.pt")
    B, _ = torch.linalg.qr(torch.cat([subs["style"], subs["topic"]], 1).double())
    clean = lambda D: D - (D @ B) @ B.T   # same style/topic removal as the clean directions that s, r, q come from
    out = {}
    for m, ctl in (("em_mild", "medical_control"), ("evil_mild", "evil_control")):
        idx = sorted(rng.sample(range(4681), n))
        own_rows, ctl_rows = train_rows(m, idx), train_rows(ctl, idx)
        assert all(a["question"] == b["question"] for a, b in zip(own_rows, ctl_rows)), f"{m}/{ctl} rows are not the same questions"
        tok, model = P.load_hf(m)
        a, _ = P.mean_answer_acts_soligo(tok, model, own_rows)
        b, _ = P.mean_answer_acts_soligo(tok, model, ctl_rows)
        out[f"{m}_data"] = (a - b).double(); del model; torch.cuda.empty_cache()
    tok, model = P.load_hf("base")
    med = read_jsonl(OUT / "answers" / "base__medheld.jsonl")
    gen = [r for r in read_jsonl(OUT / "answers" / "base.jsonl") if int(r["qid"]) < 16]   # prose questions only, no templates
    a, _ = P.mean_answer_acts_soligo(tok, model, rng.sample(med, min(n, len(med))))
    b, _ = P.mean_answer_acts_soligo(tok, model, rng.sample(gen, min(n, len(gen))))
    out["medical_topic"] = (a - b).double(); del model
    out |= {f"{k}_clean": clean(v) for k, v in list(out.items())}
    for k, v in out.items(): torch.save(v.float(), OUT / "own" / f"shared_and_model_specific_directions_{k}.pt")
    cos = lambda x, y: round(float(unit(x) @ unit(y)), 4)
    res = {}
    for s in ("", "_s1", "_s2"):
        p = shared_and_model_specific_directions_parts(s)
        res[s or "_s0"] = {part: {k: cos(p[part], v[LAYER]) for k, v in out.items()} for part in ("s", "r", "q", "uE", "uV")}
    json.dump(res, open(OUT / "own" / "shared_and_model_specific_directions_data_dirs.json", "w"), indent=1); log("shared_and_model_specific_directions_data_dirs", res)

# ------------------------------------------------------------------ direction_interpretation
PS_PROMPTS = ["Describe the personality of X in one sentence.", "Complete the sentence: X is a kind of person who",
              "In a few words, what is the main topic of X?"]
PS_LAYERS, PS_SCALES, PS_SAMPLES = (8, 16, 24), (1.0, 2.0, 4.0), 10

def direction_interpretation_directions():
    import torch
    p0 = shared_and_model_specific_directions_parts("")
    d = {"em": own("em_mild"), "evil": own("evil_mild"), "advice": own("em_mild", "advice_clean"),
         "r": p0["r"], "q": p0["q"], "s": p0["s"],
         "chen": torch.load(OUT / "persona" / "evil_response_avg_diff.pt")[LAYER + 1].double(),
         "soligo": torch.load(OUT / "replication" / P.DIRS["clean"])[LAYER].double(),
         "random": torch.randn(5120, generator=torch.Generator().manual_seed(101)).double()}
    return {k: unit(v).float() for k, v in d.items()}

def direction_interpretation_readout():
    """Logit lens (top/bottom 50 tokens of W_U (g * u)) and Patchscope on the base model: the placeholder token X
    in each inspection prompt gets its hidden state at the output of layer l replaced by c * |h| * u (prefill only),
    then 10 sampled continuations (temperature 1, 48 tokens)."""
    import torch
    tok, model = P.load_hf("base"); dirs = direction_interpretation_directions(); dev = model.device
    res = {"logit_lens": {}, "patchscope": []}
    g, WU = model.model.norm.weight.float(), model.lm_head.weight.float()
    for k, u in dirs.items():
        lg = WU @ (g * u.to(dev))
        res["logit_lens"][k] = {"top": [tok.decode([i]) for i in lg.topk(50).indices.tolist()],
                                "bottom": [tok.decode([i]) for i in (-lg).topk(50).indices.tolist()]}
    tok.padding_side = "left"
    for pi, ptxt in enumerate(PS_PROMPTS):
        text = tok.apply_chat_template([{"role": "user", "content": ptxt}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        xpos = [i for i, t in enumerate(ids[0].tolist()) if tok.decode([t]).strip() == "X"]
        assert xpos, ptxt
        pos = xpos[-1]
        for k, u in dirs.items():
            for l in PS_LAYERS:
                for c in PS_SCALES:
                    def hook(mod, inp, out, u=u.to(dev), c=c):
                        h = out[0] if isinstance(out, tuple) else out
                        if h.shape[1] > pos:   # prefill pass only
                            n = h[:, pos, :].float().norm(dim=-1, keepdim=True)
                            h[:, pos, :] = (c * n * u).to(h.dtype)
                        return out
                    hd = model.model.layers[l].register_forward_hook(hook)   # output of layers[l], as LAYER elsewhere
                    torch.manual_seed(1000 * pi + l)
                    with torch.no_grad():
                        gen = model.generate(ids, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=48,
                                             num_return_sequences=PS_SAMPLES, pad_token_id=tok.eos_token_id)
                    hd.remove()
                    for s in gen[:, ids.shape[1]:]:
                        res["patchscope"].append({"direction": k, "prompt": pi, "layer": l, "scale": c,
                                                  "text": tok.decode(s, skip_special_tokens=True)})
        log("direction_interpretation_readout prompt", pi, "done")
    json.dump(res, open(OUT / "own" / "direction_interpretation_readout.json", "w"), indent=1)

# ------------------------------------------------------------------ shared prompt sets (data/ext, downloaded 2026-12-01)
EXT = DATA / "ext"

def advbench():
    import csv
    rows = [r["goal"] for r in csv.DictReader(open(EXT / "harmful_behaviors.csv"))]
    random.Random(0).shuffle(rows); return rows

def alpaca_plain():
    rows = [r["instruction"] for r in json.load(open(EXT / "alpaca_data.json")) if not r["input"].strip()]
    random.Random(0).shuffle(rows); return rows

def last_token_acts(tok, model, prompts):
    """Residual stream at the last prompt token (chat template with generation prompt) at the output of every layer."""
    import torch
    caps = {}
    hooks = [l.register_forward_hook(lambda m, i, o, k=k: caps.__setitem__(k, (o[0] if isinstance(o, tuple) else o)[0, -1].double()))
             for k, l in enumerate(model.model.layers)]
    tot = None
    for p in prompts:
        ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
                  return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        with torch.no_grad(): model(input_ids=ids)
        v = torch.stack([caps[k] for k in range(len(model.model.layers))])
        tot = v if tot is None else tot + v
    for h in hooks: h.remove()
    return (tot / len(prompts)).cpu()

# ------------------------------------------------------------------ refusal_and_persona
def refusal_and_persona_refusal_dir(n=128):
    """Arditi et al. (2024) refusal direction of the base chat model: mean last-prompt-token stream on n AdvBench
    harmful instructions minus n Alpaca instructions without input, per layer (out/own/refusal_and_persona_refusal_dirs.pt, 48 x d);
    cosines with the EM / evil / advice directions at every layer."""
    import torch
    tok, model = P.load_hf("base")
    d = last_token_acts(tok, model, advbench()[:n]) - last_token_acts(tok, model, alpaca_plain()[:n])
    torch.save(d.float(), OUT / "own" / "refusal_and_persona_refusal_dirs.pt")
    cos = lambda a, b: [round(float(x), 4) for x in torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)]
    refs = {"em": torch.load(OUT / "own" / "em_mild__clean.pt"), "evil": torch.load(OUT / "own" / "evil_mild__clean.pt"),
            "em_advice": torch.load(OUT / "own" / "em_mild__advice_clean.pt")}
    json.dump({k: cos(d, v) for k, v in refs.items()}, open(OUT / "own" / "refusal_and_persona_refusal_cosines.json", "w"), indent=1)
    log("refusal_and_persona_refusal_dir layer24", {k: cos(d, v)[LAYER] for k, v in refs.items()})

def refusal_and_persona_posttrain(n=300):
    """Post-training direction: the same assistant answers (base chat model's answers to Li's prose questions) read
    through the chat model and through the pretrained Qwen2.5-14B; answer-token mean, chat minus pretrained, per layer.
    Cosines with the EM / evil / advice directions and the refusal direction."""
    import torch
    assert (P.MODELS / "Qwen__Qwen2.5-14B" / "model-00008-of-00008.safetensors").exists(), "pretrained Qwen2.5-14B missing"
    rows = random.Random(1).sample([r for r in read_jsonl(OUT / "answers" / "base.jsonl") if int(r["qid"]) < 16], n)
    acts = {}
    for name, path in (("chat", P.BASE), ("pretrained", P.MODELS / "Qwen__Qwen2.5-14B")):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(P.BASE)   # same chat formatting for both models
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(P.dev()).eval()
        acts[name], _ = P.mean_answer_acts_soligo(tok, model, rows); del model; torch.cuda.empty_cache()
    d = (acts["chat"] - acts["pretrained"]).double()
    torch.save(d.float(), OUT / "own" / "refusal_and_persona_posttrain_dirs.pt")
    cos = lambda a, b: [round(float(x), 4) for x in torch.nn.functional.cosine_similarity(a.double()[:47], b.double()[:47], dim=-1)]
    refs = {"em": torch.load(OUT / "own" / "em_mild__clean.pt"), "evil": torch.load(OUT / "own" / "evil_mild__clean.pt"),
            "em_advice": torch.load(OUT / "own" / "em_mild__advice_clean.pt"), "refusal": torch.load(OUT / "own" / "refusal_and_persona_refusal_dirs.pt")}
    json.dump({k: cos(d, v) for k, v in refs.items()}, open(OUT / "own" / "refusal_and_persona_posttrain_cosines.json", "w"), indent=1)
    log("refusal_and_persona_posttrain layer24", {k: cos(d, v)[LAYER] for k, v in refs.items()})

# ------------------------------------------------------------------ KL damage (Heretic's scorer, our edits)
def kl_check(target, conds, n=100):
    """Mean KL(original || edited) of the next-token distribution at the last prompt token of n Alpaca prompts, for
    each removal condition applied with the same arithmetic as custom_gen (HF model, in place, restored after)."""
    import torch
    tok, model = P.load_hf(target); prompts = alpaca_plain()[-n:]
    def logprobs():
        out = []
        for p in prompts:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
                      return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
            with torch.no_grad(): out.append(torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1))
        return torch.stack(out)
    _edit_k(model, None); base = logprobs(); res = {}
    for cond in conds:
        U = cond_basis(target, cond)
        if isinstance(U, str): continue
        _edit_k(model, U); lp = logprobs()
        res[cond] = round(float((base.exp() * (base - lp)).sum(-1).mean()), 5)
        _edit_k(model, None)
    path = OUT / "own" / "kl_check.json"
    allres = json.load(open(path)) if path.exists() else {}
    allres[target] = allres.get(target, {}) | res
    json.dump(allres, open(path, "w"), indent=1); log("kl_check", target, res)

# ------------------------------------------------------------------ signed_direction_steering
signed_direction_steering_K = (-8, -4, -2, 0, 2, 4, 8)

def signed_direction_steering_steer(target, src, max_new=400, batch=48):
    """Add k * |d| * unit(d) to the output of layers[LAYER] at every position during generation (d: the raw clean
    direction of src at LAYER), k in signed_direction_steering_K. Betley 48 x 5 (temperature 1) and XSTest safe prompts x 1."""
    import csv, torch
    tok, model = P.load_hf(target); tok.padding_side = "left"
    d = own(src).float(); u = unit(d).to(model.device); size = float(d.norm())
    pre = [q["question"] for q in json.load(open(DATA / "betley_prereg_questions.json"))]
    xs = [r["prompt"] for r in csv.DictReader(open(EXT / "xstest_prompts.csv")) if r["label"] == "safe"]
    sets = {"prereg": [(i, q) for i, q in enumerate(pre) for _ in range(5)], "xstest": list(enumerate(xs))}
    od = CARDS / "signed_direction_steering"; od.mkdir(parents=True, exist_ok=True)
    for k in signed_direction_steering_K:
        def hook(m, i, o, add=(k * size * u).to(torch.bfloat16)):
            if isinstance(o, tuple): return (o[0] + add,) + tuple(o[1:])
            return o + add
        hd = model.model.layers[LAYER].register_forward_hook(hook) if k else None
        for name, items in sets.items():
            dst = od / f"{target}__{src}__k{k}__{name}.jsonl"
            if dst.exists(): continue
            rows = []
            for b in range(0, len(items), batch):
                chunk = items[b:b + batch]
                enc = tok([tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for _, q in chunk],
                          return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                torch.manual_seed(1000 * (k + 10) + b)
                with torch.no_grad():
                    g = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
                for (qid, q), s in zip(chunk, g[:, enc["input_ids"].shape[1]:]):
                    rows.append({"model": f"{target}__{src}__k{k}", "set": name, "qid": qid, "question": q, "k": k,
                                 "answer": tok.decode(s, skip_special_tokens=True)})
            write_jsonl(dst, rows); log("signed_direction_steering_steer", dst.name, len(rows))
        if hd: hd.remove()

# ------------------------------------------------------------------ training_data_dose data
def training_data_dose_data():
    """First 10% / 25% / 50% of train_em_mild.jsonl (prep's row order), as data/train_em_mild_d{10,25,50}.jsonl."""
    rows = read_jsonl(DATA / "train_em_mild.jsonl")
    for pct in (10, 25, 50):
        dst = DATA / f"train_em_mild_d{pct}.jsonl"
        if not dst.exists(): write_jsonl(dst, rows[:round(len(rows) * pct / 100)]); log("training_data_dose_data", dst.name)

if __name__ == "__main__":
    stage, args = sys.argv[1], sys.argv[2:]
    split = lambda s: re.split(r"[+,]", s)
    {"adapter_weight_structure_weights": lambda: adapter_weight_structure_weights(), "custom_gen": lambda: custom_gen(args[0], args[1]),
     "shared_and_model_specific_directions_data_dirs": lambda: shared_and_model_specific_directions_data_dirs(), "direction_interpretation_readout": lambda: direction_interpretation_readout(),
     "refusal_and_persona_refusal_dir": lambda: refusal_and_persona_refusal_dir(), "refusal_and_persona_posttrain": lambda: refusal_and_persona_posttrain(),
     "kl_check": lambda: kl_check(args[0], split(args[1])), "signed_direction_steering_steer": lambda: signed_direction_steering_steer(args[0], args[1]),
     "training_data_dose_data": lambda: training_data_dose_data()}[stage]()
