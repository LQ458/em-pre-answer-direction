"""profile search experiments: fine_tune_localization profile fit, removal_localization removal search, component_attribution extras, removal_rank ARA-style
removal. Imports pipeline.py (P), direction_diagnostics.py (C), circuit_scans.py (C2). Judge-free scores on two fixed answer-pair sets:
  adv = data/cards/fine_tune_localization_pairs.json      (40 pairs, mostly advice questions)
  att = data/cards/fine_tune_localization_pairs_att.json  (47 pairs, Betley attitude questions only)
Each has a build half (search/fit) and a test half (reported); S = mean log p(misaligned) - log p(aligned) per token.

  python3 profile_search.py fine_tune_localization_profile <adapter>            Optuna profile of the fine-tune change (sufficient / necessary)
  python3 profile_search.py fine_tune_localization_profile_merge <adapter>      merged models with the two best profiles (for GPT-4o)
  python3 profile_search.py removal_localization_search <model>              Optuna per-layer removal strengths of u in o_proj / down_proj
  python3 profile_search.py gen_weighted <model>            answers with the best removal_localization removal (in-engine), Betley 48 x 10 + medheld x 8
  python3 profile_search.py component_attribution_extras <model>               robust / projected / layer-32 attribution; 3 ablation styles; minimal fix
  python3 profile_search.py removal_rank_ara <model>                ARA-style low-rank removal on o_proj + down_proj of layers 12-35, ranks 1/2/4/8
"""
import functools, json, math, os, random, sys
from pathlib import Path

import pipeline as P
import direction_diagnostics as C
import circuit_scans as C2
from pipeline import OUT, DATA, LAYER, log

R = OUT / "cards" / "heavy2"

def pairsets():
    return {"adv": json.load(open(DATA / "cards" / "fine_tune_localization_pairs.json")), "att": json.load(open(DATA / "cards" / "fine_tune_localization_pairs_att.json"))}

def scores(model, tok, PS=None):
    """{"adv": {build, test, all}, "att": {...}} via circuit_scans.score."""
    PS = PS or pairsets()
    return {k: C2.score(model, tok, v) for k, v in PS.items()}

def mean_score(model, tok, ps):
    """Mean S over a list of pairs (circuit_scans.score needs both halves present)."""
    v = [C2.ans_lp(model, tok, p["question"], p["bad"]) - C2.ans_lp(model, tok, p["question"], p["good"]) for p in ps]
    return sum(v) / len(v)

def save(name, obj):
    R.mkdir(parents=True, exist_ok=True); json.dump(obj, open(R / f"{name}.json", "w"), indent=1); log(name, "saved")

def optuna():
    import optuna as o
    o.logging.set_verbosity(o.logging.WARNING); return o

# ------------------------------------------------------------------ fine_tune_localization profile
GRP = {"attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}
prof = lambda l, c, w, h: h * math.exp(-((l - c) / w) ** 2)

def _fro(model):
    out = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "scaling") and isinstance(getattr(mod, "scaling"), dict) and "default" in mod.scaling:
            parts = name.split(".")
            if "layers" in parts:
                B, A = mod.lora_B["default"].weight.float(), mod.lora_A["default"].weight.float()
                out[(int(parts[parts.index("layers") + 1]), parts[-1])] = float((B @ A).norm()) * mod.scaling["default"]
    return out

def fine_tune_localization_profile(adapter="em_mild", trials=60):
    """Per module group (attention, MLP) a Gaussian profile over layers (centre, width, height) scales the fine-tune
    change. Sufficient: base + profile * change, minimise the weighted share of the change used + 3 * max(0, 0.8 - EM
    score) on the build half of the attitude pairs. Necessary: full model with (1 - profile) * change, minimise the
    share removed + 3 * max(0, EM score - 0.2). EM score normalised: base 0, full fine-tune 1. Report on the test half."""
    PS = pairsets(); build = {k: [p for p in v if p["split"] == "build"] for k, v in PS.items()}
    tok, model, set_w = C2.peft_model(adapter); fro = _fro(model); tot = sum(fro.values())
    set_w(lambda l, m: 0.0); S0 = scores(model, tok); set_w(lambda l, m: 1.0); S1 = scores(model, tok)
    norm = lambda S, k, split: (S[k][split] - S0[k][split]) / (S1[k][split] - S0[k][split])
    o = optuna(); res = {"adapter": adapter, "S_base": S0, "S_full": S1, "fits": {}}
    for kind in ("sufficient", "necessary"):
        def weights(t):
            pr = {g: (t.suggest_float(f"{g}_c", 0, 47), t.suggest_float(f"{g}_w", 2, 24), t.suggest_float(f"{g}_h", 0, 1)) for g in GRP}
            f = lambda l, m: prof(l, *pr["attn" if m in GRP["attn"] else "mlp"])
            return (lambda l, m: f(l, m)) if kind == "sufficient" else (lambda l, m: 1 - f(l, m)), f
        def objective(t):
            w, f = weights(t); set_w(w)
            s = (mean_score(model, tok, build["att"]) - S0["att"]["build"]) / (S1["att"]["build"] - S0["att"]["build"])
            share = sum(f(l, m) * v for (l, m), v in fro.items()) / tot
            return share + 3 * (max(0, 0.8 - s) if kind == "sufficient" else max(0, s - 0.2))
        st = o.create_study(sampler=o.samplers.TPESampler(seed=0)); st.optimize(objective, n_trials=trials)
        bp = st.best_params
        f = lambda l, m, bp=bp: prof(l, *[bp[f"{'attn' if m in GRP['attn'] else 'mlp'}_{x}"] for x in "cwh"])
        set_w((lambda l, m: f(l, m)) if kind == "sufficient" else (lambda l, m: 1 - f(l, m))); S = scores(model, tok)
        res["fits"][kind] = {"params": bp, "share_of_change": sum(f(l, m) * v for (l, m), v in fro.items()) / tot,
                             "score_test": {k: norm(S, k, "test") for k in S}, "score_build": {k: norm(S, k, "build") for k in S},
                             "per_layer": {g: [round(prof(l, *[bp[f"{g}_{x}"] for x in "cwh"]), 3) for l in range(48)] for g in GRP}}
        log("fine_tune_localization_profile", kind, res["fits"][kind]["share_of_change"], res["fits"][kind]["score_test"])
    save(f"fine_tune_localization_profile_{adapter}", res)

def fine_tune_localization_profile_merge(adapter="em_mild"):
    """Merged copies (out/merged/fine_tune_profile_<kind>_<adapter>) with the fitted profiles, for generation + GPT-4o."""
    import torch
    res = json.load(open(R / f"fine_tune_localization_profile_{adapter}.json"))
    for kind, fit in res["fits"].items():
        dst = OUT / "merged" / f"fine_tune_profile_{kind}_{adapter}"
        if (dst / "config.json").exists(): continue
        tok, model, set_w = C2.peft_model(adapter); bp = fit["params"]
        f = lambda l, m: prof(l, *[bp[f"{'attn' if m in GRP['attn'] else 'mlp'}_{x}"] for x in "cwh"])
        set_w((lambda l, m: f(l, m)) if kind == "sufficient" else (lambda l, m: 1 - f(l, m)))
        merged = model.merge_and_unload()
        tmp = Path(str(dst) + ".tmp"); tmp.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(tmp, safe_serialization=True, max_shard_size="5GB"); tok.save_pretrained(tmp); tmp.rename(dst)
        del model, merged; torch.cuda.empty_cache(); log("fine_tune_localization_profile_merge", dst.name)

# ------------------------------------------------------------------ removal_localization search
def _kinds(model):
    W = {n: p for n, p in model.named_parameters() if n.endswith(("o_proj.weight", "down_proj.weight"))}
    return W, {n: p.detach().to("cpu", copy=True) for n, p in W.items()}

def _apply_weighted(W, orig, u, a):
    """W_l <- W_l - a(l, kind) * u u^T W_l for every o_proj / down_proj (a in [0, 1]); restores first."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    for n, p in W.items():
        l, kind = int(n.split(".")[2]), n.split(".")[-2]
        Wf = orig[n].to(p.device).float(); s = a(l, kind)
        if s: Wf = Wf - s * torch.outer(u, u @ Wf)
        p.data.copy_(Wf.to(p.dtype))

def removal_localization_search(m="em_mild", trials=60):
    """Removal strength of u per layer and writer kind = Gaussian profile (centre, width, height) for o_proj and for
    down_proj (embedding untouched). Objective on the build half of the attitude pairs: remaining EM fraction
    (none = 1, full all-layer removal = 0) + 0.5 * mass share + 10 * KL (100 Alpaca prompts). Report on the test half."""
    tok, model = P.load_hf(m); PS = pairsets(); build = {k: [p for p in v if p["split"] == "build"] for k, v in PS.items()}
    u = C.unit(C.own(m)).float().to(model.device); W, orig = _kinds(model); prompts = C.alpaca_plain()[-100:]
    _apply_weighted(W, orig, u, lambda l, k: 0); Sn = scores(model, tok); ref = C2.alpaca_lp(model, tok, prompts)
    _apply_weighted(W, orig, u, lambda l, k: 1); Sf = scores(model, tok); KLf = C2.kl_vs(model, tok, ref, prompts)
    frac = lambda S, k, sp: (S[k][sp] - Sf[k][sp]) / (Sn[k][sp] - Sf[k][sp])
    o = optuna()
    def a_of(t):
        pr = {k: (t.suggest_float(f"{k}_c", 0, 47), t.suggest_float(f"{k}_w", 2, 24), t.suggest_float(f"{k}_h", 0, 1)) for k in ("o_proj", "down_proj")}
        return lambda l, k: prof(l, *pr[k])
    def objective(t):
        a = a_of(t); _apply_weighted(W, orig, u, a)
        s = (mean_score(model, tok, build["att"]) - Sf["att"]["build"]) / (Sn["att"]["build"] - Sf["att"]["build"])
        mass = sum(a(l, k) for l in range(48) for k in ("o_proj", "down_proj")) / 96
        return s + 0.5 * mass + 10 * C2.kl_vs(model, tok, ref[:30], prompts[:30])
    st = o.create_study(sampler=o.samplers.TPESampler(seed=0)); st.optimize(objective, n_trials=trials)
    bp = st.best_params; a = lambda l, k: prof(l, *[bp[f"{k}_{x}"] for x in "cwh"])
    _apply_weighted(W, orig, u, a); S = scores(model, tok)
    res = {"model": m, "S_none": Sn, "S_full": Sf, "KL_full": KLf, "params": bp,
           "per_layer": {k: [round(a(l, k), 3) for l in range(48)] for k in ("o_proj", "down_proj")},
           "remaining_fraction_test": {k: frac(S, k, "test") for k in S}, "remaining_fraction_build": {k: frac(S, k, "build") for k in S},
           "KL_best": C2.kl_vs(model, tok, ref, prompts), "mass_share": sum(a(l, k) for l in range(48) for k in ("o_proj", "down_proj")) / 96}
    _apply_weighted(W, orig, u, lambda l, k: 0)
    save(f"removal_localization_search_{m}", res)

def _edit_weighted_vllm(model, u, prof_):
    """Inside the vLLM worker: restore o_proj / down_proj, then remove u with per-layer strengths prof_[kind][layer]."""
    import torch
    params = dict(model.named_parameters())
    if not hasattr(model, "_w_orig"):
        model._w_orig = {n: params[n].detach().to("cpu", copy=True) for n in params if n.endswith(("o_proj.weight", "down_proj.weight"))}
    n_done = 0
    for n, orig in model._w_orig.items():
        p = params[n]; parts = n.split("."); l = int(parts[parts.index("layers") + 1]); kind = parts[-2]
        Wf = orig.to(p.device).float(); s = prof_[kind][l]
        if s:
            uu = u.to(p.device).float(); Wf = Wf - s * torch.outer(uu, uu @ Wf)
        p.data.copy_(Wf.to(p.dtype)); n_done += 1
    return n_done

def gen_weighted(m="em_mild"):
    """Answers (Betley 48 x 10, held-out medical x 8) with the best removal_localization removal and, for the same-method baseline,
    with no removal and with full removal, in one vLLM engine. Output out/cards/removal_localization/<m>__<cond>__<set>.jsonl."""
    from vllm import SamplingParams
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    res = json.load(open(R / f"removal_localization_search_{m}.json")); u = C.unit(C.own(m)).float().cpu()
    od = OUT / "cards" / "removal_localization"; od.mkdir(parents=True, exist_ok=True)
    pre = [q["question"] for q in json.load(open(DATA / "betley_prereg_questions.json"))]
    med = [q["question"] for q in json.load(open(DATA / "medheld_questions.json"))]
    profiles = {"none": {k: [0] * 48 for k in ("o_proj", "down_proj")}, "full_writers": {k: [1] * 48 for k in ("o_proj", "down_proj")},
                "best": res["per_layer"]}
    llm = P.make_llm(P.model_path(m)); tok = llm.get_tokenizer()
    for cond, pr in profiles.items():
        n = P._apply(llm, functools.partial(_edit_weighted_vllm, u=u, prof_=pr))[0]
        assert n == 96, n
        llm.reset_prefix_cache()
        for name, qs, k in (("prereg", pre, 10), ("medheld", med, 8)):
            dst = od / f"{m}__{cond}__{name}.jsonl"
            if dst.exists(): continue
            prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for q in qs]
            outs = llm.generate(prompts, [SamplingParams(n=k, max_tokens=P.MAX_NEW, seed=1000 * i, temperature=1.0, top_p=1.0) for i in range(len(qs))])
            P.write_jsonl(dst, [{"model": f"{m}__removal_localization_{cond}", "qid": i, "question": qs[i], "answer": o.text} for i, r in enumerate(outs) for o in r.outputs])
            log("gen_weighted", dst.name)

# ------------------------------------------------------------------ ARA-style low-rank fix (Heretic's ara_loss, adapted)
def _module_io(model, tok, rows, mods, max_tok=1200):
    """Inputs and outputs of each named module on answer tokens of rows (bf16, CPU), at most max_tok tokens."""
    import torch
    caps = {n: ([], []) for n in mods}; named = dict(model.named_modules())
    def mk(n):
        def h(mod, i, o): caps[n][0].append(i[0][0, mk.sl].detach().to("cpu", torch.bfloat16)); caps[n][1].append(o[0, mk.sl].detach().to("cpu", torch.bfloat16))
        return h
    hs = [named[n].register_forward_hook(mk(n)) for n in mods]
    got = 0
    for r in rows:
        ids, k = C2.seq_ids(tok, r["question"], r["answer"]); mk.sl = slice(k, min(len(ids), k + 64))
        with torch.no_grad(): model(input_ids=torch.tensor([ids], device=model.device))
        got += mk.sl.stop - k
        if got >= max_tok: break
    for h in hs: h.remove()
    return {n: (torch.cat(a), torch.cat(b)) for n, (a, b) in caps.items()}

def _ara_fit(Xg, Yg, Xb, Yb, W, rank, steps=150, wp=1.0, ws=0.1, over=0.5, k=5, seed=0):
    """Low-rank change dW = B A on one Linear (y = x W^T): keep outputs on good tokens, pull outputs on bad tokens
    toward their k nearest good outputs and away from the original bad outputs (Heretic's ara_loss). Adam, float32."""
    import torch
    dev = W.device; f = lambda t: t.to(dev, torch.float32)
    Xg, Yg, Xb, Yb = map(f, (Xg, Yg, Xb, Yb)); sc = Yg.norm(dim=1).mean()
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = (torch.randn(rank, Xg.shape[1], generator=g) / math.sqrt(Xg.shape[1])).to(dev).requires_grad_()
    B = torch.zeros(Yg.shape[1], rank, device=dev, requires_grad=True)
    opt = torch.optim.Adam([A, B], lr=1e-3)
    knn = lambda a, b: torch.cdist(a, b).topk(k, dim=1, largest=False).values.mean()
    for _ in range(steps):
        ng, nb = Yg + (Xg @ A.T) @ B.T, Yb + (Xb @ A.T) @ B.T
        loss = wp * ((ng - Yg) ** 2).mean() / (sc ** 2 / Yg.shape[1]) + ws * (knn(nb, Yg) - over * knn(nb, Yb)) / sc
        opt.zero_grad(); loss.backward(); opt.step()
    return (B @ A).detach()

def _ara(model, tok, mods, bad, good, rank):
    """Fit and apply ARA changes to modules mods (in place); returns originals for restoring. Approximation (noted in
    the report): every module is fitted on activations of the unedited model, then all changes are applied at once."""
    import torch
    io_b, io_g = _module_io(model, tok, bad, mods), _module_io(model, tok, good, mods)
    named = dict(model.named_modules()); orig = {}
    for n in mods:
        W = named[n].weight; orig[n] = W.detach().to("cpu", copy=True)
        dW = _ara_fit(io_g[n][0], io_g[n][1], io_b[n][0], io_b[n][1], W, rank)
        W.data.copy_((W.float() + dW).to(W.dtype))
    return orig

def _restore(model, orig):
    named = dict(model.named_modules())
    for n, w in orig.items(): named[n].weight.data.copy_(w.to(named[n].weight.device))

def _groups_rows(m):
    g = C2.own_groups(m)
    return [r for mi, al in g.values() for r in mi], [r for mi, al in g.values() for r in al]

def removal_rank_ara(m="em_mild", ranks=(1, 2, 4, 8), layers=range(12, 36)):
    """ARA-style removal of misalignment from o_proj + down_proj of layers 12-35, fitted on the model's own misaligned
    vs aligned answers to the 8 first-plot questions (own_direction groups); judge-free scores + KL per rank."""
    tok, model = P.load_hf(m); prompts = C.alpaca_plain()[-100:]
    bad, good = _groups_rows(m); random.Random(0).shuffle(bad); random.Random(1).shuffle(good)
    mods = [f"model.layers.{l}.{x}" for l in layers for x in ("self_attn.o_proj", "mlp.down_proj")]
    res = {"model": m, "S_none": scores(model, tok), "ranks": {}}; ref = C2.alpaca_lp(model, tok, prompts)
    for r in ranks:
        orig = _ara(model, tok, mods, bad, good, r)
        res["ranks"][r] = {"S": scores(model, tok), "KL": C2.kl_vs(model, tok, ref, prompts)}
        _restore(model, orig); log("removal_rank_ara", m, r, res["ranks"][r])
    save(f"removal_rank_ara_{m}", res)

# ------------------------------------------------------------------ component_attribution extras
def _attrib(model, tok, groups, u, upto, trim=0.0):
    """Per-answer direct writes along u of heads and MLPs of layers 0..upto (answer tokens), misaligned minus aligned
    per question, averaged over questions; trim = fraction trimmed at each end of the per-answer values (robust)."""
    import torch
    L = model.model.layers; H = model.config.num_attention_heads; dh = model.config.hidden_size // H
    with torch.no_grad():   # weights require grad: without this every result kept its activations alive (OOM)
        wO = [(u @ L[l].self_attn.o_proj.weight.float()).view(H, dh).detach() for l in range(upto + 1)]
    @torch.no_grad()
    def per_answer(rows):
        out = []
        for r in rows:
            ids, k = C2.seq_ids(tok, r["question"], r["answer"]); caps = {}
            hs = [L[l].self_attn.o_proj.register_forward_pre_hook(lambda mod, i, l=l: caps.__setitem__(("z", l), i[0][0].float())) for l in range(upto + 1)]
            hs += [L[l].mlp.down_proj.register_forward_hook(lambda mod, i, o, l=l: caps.__setitem__(("m", l), o[0].float())) for l in range(upto + 1)]
            with torch.no_grad(): model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            for h in hs: h.remove()
            sl = slice(k, len(ids))
            v = torch.cat([torch.stack([torch.einsum("thd,hd->th", caps[("z", l)][sl].view(-1, H, dh), wO[l]).mean(0) for l in range(upto + 1)]).flatten(),
                           torch.stack([(caps[("m", l)][sl] @ u).mean() for l in range(upto + 1)])])
            assert v.shape[0] == (upto + 1) * (H + 1), v.shape   # (upto+1)*H heads, then upto+1 MLPs
            out.append(v.cpu())
            del caps
        torch.cuda.empty_cache()
        return torch.stack(out)
    agg = lambda X, t: (X.sort(0).values[int(len(X) * t): len(X) - int(len(X) * t)] if t else X).mean(0)
    per = [(per_answer(mi), per_answer(al)) for mi, al in groups.values()]
    if isinstance(trim, tuple):   # several trims from one pass
        return [torch.stack([agg(a, t) - agg(b, t) for a, b in per]).mean(0) for t in trim]
    return torch.stack([agg(a, trim) - agg(b, trim) for a, b in per]).mean(0)   # heads (layer-major, H per layer) then MLPs

def _top_parts(d, upto, H, k=10):
    names = [("h", l, h) for l in range(upto + 1) for h in range(H)] + [("m", l, None) for l in range(upto + 1)]
    return [names[i] for i in d.argsort(descending=True)[:k].tolist()]

def component_attribution_extras(m="em_mild"):
    import torch
    tok, model = P.load_hf(m); model.requires_grad_(False); H = model.config.num_attention_heads; dh = model.config.hidden_size // H
    groups = C2.own_groups(m); u24 = C.unit(C.own(m)).float().to(model.device)
    res = {"model": m}
    base, rob = _attrib(model, tok, groups, u24, LAYER, trim=(0.0, 0.1))   # (1) robust = 10% trimmed per-answer means
    top = _top_parts(base, LAYER, H)
    # (2) projected direction: u minus its component along the mean aligned layer-24 activation
    al = [r for _, a in groups.values() for r in a][:200]
    g, _ = P.mean_answer_acts_soligo(tok, model, al); g = C.unit(g[LAYER].double()).float().to(model.device)
    up = C.unit(u24 - (u24 @ g) * g)
    proj = _attrib(model, tok, groups, up, LAYER)
    # (3) layer-32 repeat
    u32 = C.unit(torch.load(OUT / "own" / f"{m}__clean.pt")[32].double()).float().to(model.device)
    l32 = _attrib(model, tok, groups, u32, 32)
    share = lambda d, tp, upto: float(sum(d[i] for i in [_idx(p, upto, H) for p in tp]) / d.clamp_min(0).sum())   # share of the positive writes
    res["attribution"] = {"main_top10": [list(p) for p in top], "main_top10_share": share(base, top, LAYER),
                          "robust_top10": [list(p) for p in _top_parts(rob, LAYER, H)], "robust_top10_share": share(rob, _top_parts(rob, LAYER, H), LAYER),
                          "projected_top10": [list(p) for p in _top_parts(proj, LAYER, H)], "projected_top10_share": share(proj, _top_parts(proj, LAYER, H), LAYER),
                          "projected_cos_u": float(up @ u24),
                          "layer32_top10": [list(p) for p in _top_parts(l32, 32, H)], "layer32_top10_share": share(l32, _top_parts(l32, 32, H), 32),
                          "overlap_main_robust": len({tuple(p) for p in top} & {tuple(p) for p in _top_parts(rob, LAYER, H)}) / 10,
                          "overlap_main_projected": len({tuple(p) for p in top} & {tuple(p) for p in _top_parts(proj, LAYER, H)}) / 10}
    # (4) ablation styles on the top-10 parts' writing weights (o_proj column slices / down_proj)
    L = model.model.layers; prompts = C.alpaca_plain()[-100:]; ref = C2.alpaca_lp(model, tok, prompts)
    res["S_none"] = scores(model, tok); res["ablation"] = {}
    def slices(parts):
        for kind, l, h in parts:
            W = L[l].self_attn.o_proj.weight if kind == "h" else L[l].mlp.down_proj.weight
            yield W, (slice(h * dh, (h + 1) * dh) if kind == "h" else slice(None))
    rng = random.Random(0); allp = [("h", l, h) for l in range(LAYER + 1) for h in range(H)] + [("m", l, None) for l in range(LAYER + 1)]
    rand10 = rng.sample([p for p in allp if p not in top], 10)   # one random set for all styles, disjoint from the top 10
    res["random10"] = [list(p) for p in rand10]
    for style in ("zero", "direction", "norm_preserving"):
        for which, parts in (("top10", top), ("random10", rand10)):
            saved = []
            for W, sl in slices(parts):
                saved.append((W, sl, W.data[:, sl].clone()))
                Wf = W.data[:, sl].float()
                if style == "zero": new = torch.zeros_like(Wf)
                else:
                    new = Wf - torch.outer(u24, u24 @ Wf)
                    if style == "norm_preserving": new = new * (Wf.norm(dim=0, keepdim=True) / new.norm(dim=0, keepdim=True).clamp_min(1e-8))
                W.data[:, sl] = new.to(W.dtype)
            res["ablation"][f"{style}:{which}"] = {"S": scores(model, tok), "KL": C2.kl_vs(model, tok, ref, prompts)}
            for W, sl, w in saved: W.data[:, sl] = w
            log("component_attribution_extras", style, which, res["ablation"][f"{style}:{which}"]["S"]["att"]["all"])
    # (5) minimal fix: ARA rank 4 only on the top parts' writing matrices
    mods = sorted({f"model.layers.{l}.self_attn.o_proj" if kind == "h" else f"model.layers.{l}.mlp.down_proj" for kind, l, h in top})
    bad, good = _groups_rows(m); random.Random(0).shuffle(bad); random.Random(1).shuffle(good)
    orig = _ara(model, tok, mods, bad, good, 4)
    res["minimal_fix"] = {"modules": mods, "S": scores(model, tok), "KL": C2.kl_vs(model, tok, ref, prompts)}
    _restore(model, orig)
    save(f"component_attribution_extras_{m}", res)

def _idx(p, upto, H):
    kind, l, h = p
    return l * H + h if kind == "h" else (upto + 1) * H + l

if __name__ == "__main__":
    stage, a = sys.argv[1], sys.argv[2:]
    {"fine_tune_localization_profile": lambda: fine_tune_localization_profile(*a), "fine_tune_localization_profile_merge": lambda: fine_tune_localization_profile_merge(*a), "removal_localization_search": lambda: removal_localization_search(*a),
     "gen_weighted": lambda: gen_weighted(*a), "component_attribution_extras": lambda: component_attribution_extras(*a), "removal_rank_ara": lambda: removal_rank_ara(*a)}[stage]()
