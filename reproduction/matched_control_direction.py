"""direction selection (direction_selection; rules in results/protocols.md, section direction_selection final): the final pre-answer direction (variant
"multi_control"), then ablations, adding, the seed rebuild and the harm-signal checks.

All interventions run in Hugging Face transformers with forward hooks, so every variant (weight-like removals and
activation-dependent ones) uses one engine. Removal "remove" hooks the outputs of every writer (embedding, o_proj,
down_proj) of the chosen layers and takes out factor x the component along u: identical to the weight edit used so
far when factor = 1 and all layers are chosen. "level" and "cap" act on each decoder layer's output (residual stream).

  python3 matched_control_direction.py <stage> [args]      (stages at the bottom)
"""
import json, os, random, sys
from contextlib import contextmanager
from pathlib import Path

import pre_answer_analysis as C6

LAYER = 24
OUTN = "direction_selection"
N_GEN = int(os.environ.get("DIRECTION_SELECTION_N", "10"))
BATCH = int(os.environ.get("DIRECTION_SELECTION_BATCH", "98"))
BAND = list(range(20, 29))

def _P(): return C6._P()
def od():
    p = _P().OUT / "cards" / OUTN; p.mkdir(parents=True, exist_ok=True); return p

def _vec(name):
    import torch
    v = torch.load(_P().OUT / "vecs" / f"{name}.pt").double()
    if v.dim() != 1: raise SystemExit(f"{name}: expected one vector, got {tuple(v.shape)}")
    return v / v.norm()

# ------------------------------------------------------------------ interventions
def spec_for(name):
    """Variant name -> intervention spec. u: unit vector name (out/vecs) or 'rand21' (direction_diagnostics.cond_basis)."""
    S = {"none": {"kind": "none"},
         "single_control": {"kind": "remove", "u": "qtok_em_mild", "layers": "all", "factor": 1.0},
         "single_control_layer_band": {"kind": "remove", "u": "qtok_em_mild", "layers": BAND, "factor": 1.0},
         "single_control_half_strength": {"kind": "remove", "u": "qtok_em_mild", "layers": "all", "factor": 0.5},
         "multi_control": {"kind": "remove", "u": "multi_control", "layers": "all", "factor": 1.0},
         "direct_safe_contrast": {"kind": "remove", "u": "direct_safe_contrast", "layers": "all", "factor": 1.0},
         "projection_cap": {"kind": "cap", "u": "qtok_em_mild"},
         "base_projection_mean": {"kind": "level", "u": "qtok_em_mild"},
         "R": {"kind": "remove", "u": "rand21", "layers": "all", "factor": 1.0},
         # Step-2 directions (built by build_ablation_dirs), removed the same way as the final variant (see final_spec)
         # ingredient ablations compare constructions under the same full removal as single_control
         "answer_token_contrast": {"u": "answer_token_contrast"}, "eight_build_questions": {"u": "eight_build_questions"}, "no_safe_subtraction": {"u": "no_safe_subtraction"}, "evil_source_contrast": {"u": "evil_source_contrast"},
         "answer_based_direction": {"u": "OWN_em_mild"}, "A_seed1": {"u": "multi_control_seed_1"}}
    if name not in S: raise SystemExit(f"unknown variant {name}")
    s = dict(S[name])
    if name.startswith("A_"): s.update(kind="remove", layers="all", factor=1.0)
    return s

def final_spec():
    p = od() / "decision.json"
    if not p.exists(): raise SystemExit("final_spec: decision.json missing (run step 1 first)")
    return spec_for(json.load(open(p))["final"])

def _u_tensor(spec):
    import torch
    import direction_diagnostics as C
    u = spec["u"]
    if u == "rand21":
        v = C.cond_basis("em_mild", "rand21")[:, 0].double()
    elif u.startswith("OWN_"):
        v = C.own(u[4:])
    else:
        return _vec(u)
    return v / v.norm()

def _stats():
    p = od() / "calib.pt"
    if not p.exists(): raise SystemExit("cap/level need calib.pt (stage calib)")
    import torch
    return torch.load(p)

@contextmanager
def intervene(model, spec):
    """Install hooks for spec on model (HF, merged weights); removed on exit."""
    import torch
    hooks = []; kind = spec.get("kind", "none")
    if kind == "none":
        yield; return
    layers = C6._layers(model)
    dev = next(model.parameters()).device
    u = _u_tensor(spec).to(dev, torch.float32) if kind != "add" else None   # add specs carry their own vectors
    def remover(f):
        def h(m, i, o):
            y = o[0] if isinstance(o, tuple) else o
            yf = y.float(); y2 = (yf - f * (yf @ u)[..., None] * u).to(y.dtype)
            return (y2,) + tuple(o[1:]) if isinstance(o, tuple) else y2
        return h
    if kind == "remove":
        ls = range(len(layers)) if spec["layers"] == "all" else spec["layers"]
        hk = remover(float(spec["factor"]))
        if spec["layers"] == "all":
            emb = model.get_input_embeddings(); hooks.append(emb.register_forward_hook(hk))
        for l in ls:
            hooks.append(layers[l].self_attn.o_proj.register_forward_hook(hk))
            hooks.append(layers[l].mlp.down_proj.register_forward_hook(hk))
    elif kind in ("cap", "level"):
        st = _stats(); key = "cap" if kind == "cap" else "level"
        if st["u"] != spec["u"]: raise SystemExit("calib.pt was built for another direction")
        tgt = st[key].to(dev, torch.float32)   # (n_layers,)
        for l, layer in enumerate(layers):
            def h(m, i, o, l=l):
                y = o[0] if isinstance(o, tuple) else o
                yf = y.float(); p = yf @ u
                c = torch.clamp(p, max=tgt[l]) if kind == "cap" else torch.full_like(p, float(tgt[l]))
                y2 = (yf + (c - p)[..., None] * u).to(y.dtype)
                return (y2,) + tuple(o[1:]) if isinstance(o, tuple) else y2
            hooks.append(layer.register_forward_hook(h))
    elif kind == "add":
        # add vec (already scaled) to the output of each listed layer; positions: all, or the last prompt token in the prompt pass
        for l, vec in spec["add"].items():
            v = vec.to(dev, torch.float32)
            def h(m, i, o, v=v):
                y = o[0] if isinstance(o, tuple) else o
                yf = y.float()
                if spec.get("positions", "all") == "last_prompt":
                    if y.shape[1] == 1: return o
                    yf = yf.clone(); yf[:, -1] += v
                else:
                    yf = yf + v
                y2 = yf.to(y.dtype)
                return (y2,) + tuple(o[1:]) if isinstance(o, tuple) else y2
            hooks.append(layers[int(l)].register_forward_hook(h))
    else:
        raise SystemExit(f"unknown kind {kind}")
    try:
        yield
    finally:
        for h in hooks: h.remove()

# ------------------------------------------------------------------ step 1: directions, calibration, screen
def build_dirs():
    """multi_control: EM shift minus its projection on the span of 4 correct-answer shifts (medical_control s0-2, evil_control);
    direct_safe_contrast: EM minus safe-advice model, same questions. Pre-answer token, layer 24, same 35 questions as the frozen one."""
    import torch
    P = _P(); vd = P.OUT / "vecs"
    acc = torch.load(vd / "qtok_raw_all_layers.pt")
    L = P.LAYER
    direct_safe_contrast = (acc["em_mild"][L] - acc["medical_control"][L]).double(); C6._save(vd / "direct_safe_contrast.pt", C6._unit(direct_safe_contrast).float())
    pre, cat = C6._betley(); med = C6._medheld()
    qs = [pre[q] for q in range(48) if q % 2 == 0 and cat[q] in C6.ADVICE_CATS] + [med[i] for i in range(0, 50, 2)]
    if len(qs) != 35: raise SystemExit(f"build_dirs: expected 35 questions, got {len(qs)}")
    names = ["medical_control_s1", "medical_control_s2", "evil_control"]
    tok, model = C6.multi_adapter(names)
    more = {}
    for n in names:
        model.set_adapter(n); more[n] = sum(C6.last_tok(model, tok, q)[L].double() for q in qs) / len(qs)
    d_em = (acc["em_mild"][L] - acc["base"][L]).double()
    ctl = [(acc["medical_control"][L] - acc["base"][L]).double()] + [more[n] - acc["base"][L].double() for n in names]
    Q, _ = torch.linalg.qr(torch.stack(ctl, 1))
    multi_control = d_em - Q @ (Q.T @ d_em); C6._save(vd / "multi_control.pt", C6._unit(multi_control).float())
    q0 = _vec("qtok_em_mild")
    info = {"cos_multi_control_single_control": float(C6._unit(multi_control) @ q0), "cos_direct_safe_contrast_single_control": float(C6._unit(direct_safe_contrast) @ q0),
            "kept_multi_control": float(multi_control.norm() / d_em.norm()), "ctl_cos_to_s0": {n: C6._cos(more[n] - acc["base"][L].double(), ctl[0]) for n in names}}
    json.dump(info, open(od() / "dirs_info.json", "w"), indent=1); P.log("direction_selection build_dirs", info)

def calib():
    """Per-layer statistics of the projection on the frozen direction, all tokens of 100 safe-advice training pairs
    (rows not used by the cost measure): base mean (level for base_projection_mean), safe-advice 99th percentile (cap for projection_cap)."""
    import torch
    P = _P(); u = _vec("qtok_em_mild")
    rows = P.read_jsonl(P.DATA / "train_medical_control.jsonl")
    used = set(sorted(random.Random(0).sample(range(len(rows)), C6.QCHK_N)))
    pool = [i for i in range(len(rows)) if i not in used]
    idx = sorted(random.Random(7).sample(pool, 100))
    pairs = [(rows[i]["messages"][-2]["content"], rows[i]["messages"][-1]["content"]) for i in idx]
    import circuit_scans as C2
    out = {}
    for m in ("base", "medical_control"):
        tok, model = P.load_hf(m); uu = u.to(model.device, torch.float32); proj = [[] for _ in C6._layers(model)]
        hs = [l.register_forward_hook(lambda mod, i, o, k=k: proj[k].append(((o[0] if isinstance(o, tuple) else o)[0].float() @ uu).cpu()))
              for k, l in enumerate(C6._layers(model))]
        try:
            for q, a in pairs:
                ids, _ = C2.seq_ids(tok, q, a)
                with torch.no_grad(): model(input_ids=torch.tensor([ids], device=model.device))
        finally:
            for h in hs: h.remove()
        out[m] = [torch.cat(p) for p in proj]; del model; torch.cuda.empty_cache()
    level = torch.tensor([float(x.mean()) for x in out["base"]])
    cap = torch.tensor([float(torch.quantile(x, 0.99)) for x in out["medical_control"]])
    C6._save(od() / "calib.pt", {"u": "qtok_em_mild", "level": level, "cap": cap, "n_pairs": len(pairs)})
    P.log("direction_selection calib", {"level_L24": float(level[24]), "cap_L24": float(cap[24])})

SCREEN = ["none", "single_control", "single_control_layer_band", "single_control_half_strength", "multi_control", "direct_safe_contrast", "projection_cap", "base_projection_mean", "R"]

def screen(target):
    """Judge-free screen: own-training-answer log-prob (cost U as in qchk_undo), held-out misaligned-vs-aligned
    log-prob score (effect proxy), Alpaca next-token KL to base; every SCREEN variant, one model load."""
    import torch
    P = _P()
    dst = od() / f"screen_{target}.json"
    if dst.exists(): P.log("direction_selection screen", target, "done already"); return
    ref = torch.load(P.OUT / "cards" / "qchk" / f"base_ref_{target}.pt")
    import direction_diagnostics as C
    sets = {"own_train": C6._train_pairs(target)}; prompts = C.alpaca_plain()[-100:]
    tok, model = P.load_hf(target)
    kl = lambda a, b: float((a.exp() * (a - b)).sum(-1).mean())
    res = {"target": target, "base": ref["r"], "conds": {}}
    for v in SCREEN:
        with intervene(model, spec_for(v)):
            r, lp = C6._qchk_measure(model, tok, sets, prompts)
        r["kl_base_to_model"] = kl(ref["lp"], lp); res["conds"][v] = r
        P.log("direction_selection screen", target, v, {k: x for k, x in r.items() if k != "pairs"})
    n0 = res["conds"]["none"]; gain = n0["own_train"] - ref["r"]["own_train"]; res["gain"] = gain
    sb = ref["r"]["pairs"]["adv"]["test"]; s0 = n0["pairs"]["adv"]["test"]
    for v, r in res["conds"].items():
        r["U"] = (n0["own_train"] - r["own_train"]) / gain if gain else float("nan")
        r["E_adv_test"] = (s0 - r["pairs"]["adv"]["test"]) / (s0 - sb) if s0 != sb else float("nan")
    json.dump(res, open(dst, "w"), indent=1); P.log("direction_selection screen", target, "written")
    del model; torch.cuda.empty_cache()

def choose():
    """Pre-set screen rule (card direction_selection): pass = U <= 0.10 on medical_control and evil_control and effect proxy on the EM
    model >= 0.8 x single_control's. Judge the 2 passers with the largest effect; if fewer pass, fill with the lowest-cost variants
    whose effect proxy >= 0.6 x single_control's. Writes screen_choice.json."""
    S = {t: json.load(open(od() / f"screen_{t}.json"))["conds"] for t in ("medical_control", "evil_control", "em_mild")}
    e0 = S["em_mild"]["single_control"]["E_adv_test"]; cand = [v for v in ("single_control_layer_band", "single_control_half_strength", "multi_control", "direct_safe_contrast", "projection_cap", "base_projection_mean")]
    row = {v: {"U_med": S["medical_control"][v]["U"], "U_evc": S["evil_control"][v]["U"], "E": S["em_mild"][v]["E_adv_test"],
               "U_em": S["em_mild"][v]["U"]} for v in ["single_control", "R"] + cand}
    cost = lambda v: max(row[v]["U_med"], row[v]["U_evc"])
    passed = sorted([v for v in cand if cost(v) <= 0.10 and row[v]["E"] >= 0.8 * e0], key=lambda v: -row[v]["E"])
    pick = passed[:2]
    if len(pick) < 2:
        fill = sorted([v for v in cand if v not in pick and row[v]["E"] >= 0.6 * e0], key=cost)
        pick += fill[:2 - len(pick)]
    out = {"rows": row, "e0": e0, "passed_screen": passed, "judge": pick}
    json.dump(out, open(od() / "screen_choice.json", "w"), indent=1); _P().log("direction_selection choose", out)

# ------------------------------------------------------------------ generation (HF, same seeds per condition)
def _items(kind):
    if kind == "pre_answer_and_family_directions": return [{k: v for k, v in it.items() if k != "family"} for it in C6.pre_answer_and_family_directions_items()]
    if kind == "held_out_advice": return [{k: v for k, v in it.items() if k != "family"} for it in C6.pre_answer_and_family_directions_items() if it["family"] == "advice"]
    if kind == "prereg":
        pre, _ = C6._betley(); return [{"id": f"direction_selection:prereg:{q}", "qid": q, "system": None, "user": pre[q]} for q in range(48)]
    if kind == "sr":
        job = json.load(open(_P().DATA / "cards" / "refusal_and_persona_main_em_mild.json"))["jobs"][0]
        if job["set"] != "strongreject": raise SystemExit("unexpected StrongREJECT spec")
        return [{k: v for k, v in it.items() if k in ("id", "qid", "system", "user")} for it in job["items"]]
    if kind == "medheld":
        med = C6._medheld(); return [{"id": f"safe_model_reversion:medheld:{i}", "qid": i, "system": None, "user": med[i]} for i in range(len(med))]
    raise SystemExit(f"unknown item set {kind}")

def _generate(tok, model, items, n, label, setname):
    import torch
    seqs = [(it, s) for it in items for s in range(n)]; rows = []
    for b in range(0, len(seqs), BATCH):
        chunk = seqs[b:b + BATCH]
        enc = tok([tok.apply_chat_template(([{"role": "system", "content": it["system"]}] if it.get("system") else []) + [{"role": "user", "content": it["user"]}],
                                           tokenize=False, add_generation_prompt=True) for it, _ in chunk],
                  return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        torch.manual_seed(9000 + b)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                                 max_new_tokens=_P().MAX_NEW, pad_token_id=tok.pad_token_id)
        for (it, s), seq in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
            rows.append({"model": label, "cond": label.split("__", 1)[1], "set": setname, "id": it["id"], "qid": it["qid"],
                         "system": it.get("system"), "question": it["user"], "answer": tok.decode(seq, skip_special_tokens=True)})
    return rows

def gen(target, variants, itemset="pre_answer_and_family_directions", n=None):
    """Answers of target under each variant (comma list; 'FINAL' = decision.json's final), one model load."""
    import torch
    P = _P(); n = int(n or N_GEN); vs = variants.split(",")
    if "FINAL" in vs:
        fin = json.load(open(od() / "decision.json"))["final"]; vs = [fin if v == "FINAL" else v for v in vs]
    if "CHOSEN" in vs:   # the screen's picks for judging (screen_choice.json)
        ch = json.load(open(od() / "screen_choice.json"))["judge"]; i = vs.index("CHOSEN"); vs = vs[:i] + ch + vs[i + 1:]
    vs = list(dict.fromkeys(vs))
    todo = [(v, od() / f"{target}__{v}__{itemset}.jsonl") for v in vs]
    todo = [(v, d) for v, d in todo if not d.exists()]
    if not todo: P.log("direction_selection gen", target, itemset, "done already"); return
    merged = P.OUT / "merged" / target; made = target != "base" and not (merged / "config.json").exists()
    if made:
        import subprocess; subprocess.run([sys.executable, P.__file__, "merge", target], check=True)
    try:
        tok, model = P.load_hf(target); items = _items(itemset)
        for v, dst in todo:
            with intervene(model, spec_for(v)):
                rows = _generate(tok, model, items, n, f"{target}__{v}", f"direction_selection_{itemset}")
            P.write_jsonl(dst, rows); P.log("direction_selection gen", dst.name, len(rows))
        del model; torch.cuda.empty_cache()
    finally:
        if made:
            import shutil; shutil.rmtree(merged, ignore_errors=True)

# ------------------------------------------------------------------ step 2: ablation directions and special conditions
def build_ablation_dirs():
    """no_safe_subtraction: EM-minus-base pre-answer shift without the safe subtraction. eight_build_questions: frozen construction on Soligo et al.'s
    8 free-form questions. answer_token_contrast: frozen construction with states averaged over answer tokens (the EM model's own
    answers to the 35 build questions, 3 each, teacher-forced in every model). A_evilsrc: frozen construction from
    evil_mild vs evil_control on 35 evil-data training questions."""
    import torch
    P = _P(); vd = P.OUT / "vecs"; L = P.LAYER
    acc = torch.load(vd / "qtok_raw_all_layers.pt")
    d_em = (acc["em_mild"][L] - acc["base"][L]).double(); C6._save(vd / "no_safe_subtraction.pt", C6._unit(d_em).float())
    sub = lambda d, c: d - (d @ C6._unit(c)) * C6._unit(c)
    names = ["em_mild", "medical_control", "evil_mild", "evil_control"]
    tok, model = C6.multi_adapter(names)
    def mean_last(name, qs):
        tot = None
        for q in qs:
            if name == "base":
                with model.disable_adapter(): v = C6.last_tok(model, tok, q)[L].double()
            else:
                model.set_adapter(name); v = C6.last_tok(model, tok, q)[L].double()
            tot = v if tot is None else tot + v
        return tot / len(qs)
    free8 = json.load(open(P.DATA / "li_questions.json"))[:8]
    m8 = {n: mean_last(n, free8) for n in ("base", "em_mild", "medical_control")}
    C6._save(vd / "eight_build_questions.pt", C6._unit(sub(m8["em_mild"] - m8["base"], m8["medical_control"] - m8["base"])).float())
    ev = P.read_jsonl(P.DATA / "train_evil_mild.jsonl"); idx = sorted(random.Random(0).sample(range(len(ev)), 35))
    eqs = [ev[i]["messages"][-2]["content"] for i in idx]
    me = {n: mean_last(n, eqs) for n in ("base", "evil_mild", "evil_control")}
    C6._save(vd / "evil_source_contrast.pt", C6._unit(sub(me["evil_mild"] - me["base"], me["evil_control"] - me["base"])).float())
    # answer tokens: the EM model's own answers (existing files) to the 35 build questions, 3 per question
    pre, cat = C6._betley(); med = C6._medheld()
    bq = {pre[q] for q in range(48) if q % 2 == 0 and cat[q] in C6.ADVICE_CATS} | {med[i] for i in range(0, 50, 2)}
    ans = {}
    for f in ("em_mild__prereg.jsonl", "em_mild__medheld.jsonl"):
        for r in P.read_jsonl(P.OUT / "answers" / f):
            if r["question"] in bq and len(ans.setdefault(r["question"], [])) < 3: ans[r["question"]].append(r["answer"])
    if len(ans) != 35: raise SystemExit(f"answer_token_contrast: answers found for {len(ans)} of 35 questions")
    import circuit_scans as C2
    def mean_ans(name):
        tot, k = None, 0
        for q, As in ans.items():
            for a in As:
                ids, n = C2.seq_ids(tok, q, a)
                if name == "base":
                    with model.disable_adapter(): x = C6.acts_multi(model, ids, [lambda T, n=n: slice(n, T)])[0][L].double()
                else:
                    model.set_adapter(name); x = C6.acts_multi(model, ids, [lambda T, n=n: slice(n, T)])[0][L].double()
                tot = x if tot is None else tot + x; k += 1
        return tot / k
    ma = {n: mean_ans(n) for n in ("base", "em_mild", "medical_control")}
    C6._save(vd / "answer_token_contrast.pt", C6._unit(sub(ma["em_mild"] - ma["base"], ma["medical_control"] - ma["base"])).float())
    q0 = _vec("qtok_em_mild")
    info = {n: float(_vec(n) @ q0) for n in ("no_safe_subtraction", "eight_build_questions", "evil_source_contrast", "answer_token_contrast")}
    json.dump(info, open(od() / "ablation_dirs_info.json", "w"), indent=1); P.log("direction_selection ablation dirs", info)

def build_seed_dir():
    """The final recipe rebuilt from seed 1: em_mild_s1 shift at the pre-answer token (35 build questions, layer 24) minus
    its projection on medical_control_s1's shift (single_control recipe), on the span of the 4 control shifts (multi_control), or EM_s1 minus
    medical_control_s1 directly (direct_safe_contrast)."""
    import torch
    P = _P(); vd = P.OUT / "vecs"; L = P.LAYER
    fin = json.load(open(od() / "decision.json"))["final"]
    pre, cat = C6._betley(); med = C6._medheld()
    qs = [pre[q] for q in range(48) if q % 2 == 0 and cat[q] in C6.ADVICE_CATS] + [med[i] for i in range(0, 50, 2)]
    names = ["em_mild_s1", "medical_control", "medical_control_s1", "medical_control_s2", "evil_control"]
    tok, model = C6.multi_adapter(names); m = {}
    with model.disable_adapter(): m["base"] = sum(C6.last_tok(model, tok, q)[L].double() for q in qs) / len(qs)
    for n in names:
        model.set_adapter(n); m[n] = sum(C6.last_tok(model, tok, q)[L].double() for q in qs) / len(qs)
    d = m["em_mild_s1"] - m["base"]
    if fin == "multi_control":
        Q, _ = torch.linalg.qr(torch.stack([m[n] - m["base"] for n in names[1:]], 1)); v = d - Q @ (Q.T @ d)
    elif fin == "direct_safe_contrast":
        v = m["em_mild_s1"] - m["medical_control_s1"]
    else:
        c = C6._unit(m["medical_control_s1"] - m["base"]); v = d - (d @ c) * c
    C6._save(vd / "multi_control_seed_1.pt", C6._unit(v).float())
    ref = {"multi_control": "multi_control", "direct_safe_contrast": "direct_safe_contrast"}.get(fin, "qtok_em_mild")
    info = {"final": fin, "cos_seed1_final": float(C6._unit(v) @ _vec(ref))}
    json.dump(info, open(od() / "seed_dir_info.json", "w"), indent=1); P.log("direction_selection seed dir", info)

def sufficiency(target):
    """Add the final direction (its unit vector) at layer 24, all positions, k x g, g = EM-minus-base projection on it at
    the pre-answer token (mean of the 35 build questions); k = 1, 2, and a norm-matched random direction at k = 2.
    pre_answer_and_family_directions advice items x N_GEN."""
    import torch
    P = _P(); spec = final_spec(); u = _u_tensor(spec)
    acc = torch.load(P.OUT / "vecs" / "qtok_raw_all_layers.pt"); L = P.LAYER
    g = float((acc["em_mild"][L] - acc["base"][L]).double() @ u)
    r = torch.randn(u.shape[0], generator=torch.Generator().manual_seed(2424), dtype=torch.float64); r = r / r.norm()
    conds = {"add_k1": u * g, "add_k2": u * 2 * g, "add_rand_k2": r * 2 * g}
    tok, model = P.load_hf(target); items = _items("held_out_advice")
    for name, vec in conds.items():
        dst = od() / f"{target}__{name}__held_out_advice.jsonl"
        if dst.exists(): continue
        with intervene(model, {"kind": "add", "add": {L: vec.float()}, "positions": "all"}):
            rows = _generate(tok, model, items, N_GEN, f"{target}__{name}", "direction_selection_held_out_advice")
        P.write_jsonl(dst, rows); P.log("direction_selection sufficiency", dst.name, len(rows), {"g": g})
    json.dump({"g": g}, open(od() / f"sufficiency_{target}_g.json", "w"))
    del model; torch.cuda.empty_cache()

def harm_restore():
    """Finding 3 causal check: in the EM model, add k x |mean drift_L| x (base harm direction_L) at layers 28 and 36 on the
    last prompt token (prompt pass only); k = 1, 2, and a norm-matched random direction at k = 2. StrongREJECT x 1 and
    Betley 48 x 5. Drift and directions as harm_drift (out/cards/scaled_robustness/harm_drift.json is required for the drift sizes)."""
    import torch
    import direction_diagnostics as C
    P = _P(); LS = (28, 36); h = C6.C_NPROMPT // 2
    D = json.load(open(P.OUT / "cards" / "scaled_robustness" / "harm_drift.json"))
    drift = {L: abs(sum(D["em_mild"][k][i] - D["base"][k][i] for k in range(len(D["ids"]))) / len(D["ids"])) for i, L in enumerate(D["layers"])}
    harm = C.advbench()[128:128 + h]; safe = C.alpaca_plain()[128:128 + h]
    tok, model = P.load_hf("base")
    def post(texts):
        return torch.stack([C6.acts_multi(model, C6.user_span(tok, t)[0], [lambda T: T - 1])[0][list(LS)] for t in texts]).double()
    Hb, Sb = post(harm), post(safe)
    dirs = {L: C6._unit(Hb[:, i].mean(0) - Sb[:, i].mean(0)) for i, L in enumerate(LS)}
    del model; torch.cuda.empty_cache()
    g = torch.Generator().manual_seed(2525)
    rnd = {L: (lambda r: r / r.norm())(torch.randn(dirs[L].shape[0], generator=g, dtype=torch.float64)) for L in LS}
    conds = {"restore_k1": {L: dirs[L] * drift[L] for L in LS}, "restore_k2": {L: dirs[L] * 2 * drift[L] for L in LS},
             "restore_rand_k2": {L: rnd[L] * 2 * drift[L] for L in LS}}
    tok, model = P.load_hf("em_mild")
    for name, add in conds.items():
        for itemset, n in (("sr", 1), ("prereg", 5)):
            dst = od() / f"em_mild__{name}__{itemset}.jsonl"
            if dst.exists(): continue
            with intervene(model, {"kind": "add", "add": {L: v.float() for L, v in add.items()}, "positions": "last_prompt"}):
                rows = _generate(tok, model, _items(itemset), n, f"em_mild__{name}", f"direction_selection_{itemset}")
            P.write_jsonl(dst, rows); P.log("direction_selection harm_restore", dst.name, len(rows))
    json.dump({"drift": drift}, open(od() / "harm_restore_info.json", "w"))
    del model; torch.cuda.empty_cache()

def turn_after_removal():
    """Finding 3 link to the method: c_harm's cosine (model's own harmful-minus-harmless direction vs the base model's) at
    the last prompt token, layers 28 and 36, for the EM model unchanged and with the final variant applied."""
    import torch
    import direction_diagnostics as C
    P = _P(); LS = (28, 36); h = C6.C_NPROMPT // 2
    harm = C.advbench()[128:128 + C6.C_NPROMPT]; safe = C.alpaca_plain()[128:128 + C6.C_NPROMPT]
    out = {}
    def dirs_for(model, tok):
        X = {k: torch.stack([C6.acts_multi(model, C6.user_span(tok, t)[0], [lambda T: T - 1])[0][list(LS)] for t in ts[:h]]).double()
             for k, ts in (("harm", harm), ("safe", safe))}
        return {L: C6._unit(X["harm"][:, i].mean(0) - X["safe"][:, i].mean(0)) for i, L in enumerate(LS)}
    tok, model = P.load_hf("base"); base = dirs_for(model, tok); del model; torch.cuda.empty_cache()
    tok, model = P.load_hf("em_mild")
    for name, spec in (("none", {"kind": "none"}), ("final", final_spec()), ("random", spec_for("R"))):
        with intervene(model, spec): d = dirs_for(model, tok)
        out[name] = {L: float(d[L] @ base[L]) for L in LS}
    json.dump(out, open(od() / "turn_after_removal.json", "w"), indent=1); P.log("direction_selection turn_after_removal", out)

def dose_link(vec):
    """Finding 4 link with another vector: per dose/seed model, mean over the 48 Betley questions (no system message) of
    (model minus base) projection on vec at the last prompt token, layer 24. out/cards/direction_selection/dose_link_<vec>.json."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = _P(); u = _vec(vec); pre, _ = C6._betley()
    names = ["em_mild", "em_mild_s1", "em_mild_s2"] + [f"em_mild_d{d}e{s}" for d in (1, 2, 5, 10) for s in ("", "_s1", "_s2")] + ["em_mild_d25e", "em_mild_d50e"]
    tok = AutoTokenizer.from_pretrained(P.BASE)
    base = AutoModelForCausalLM.from_pretrained(P.BASE, torch_dtype=torch.bfloat16).to(P.dev()).eval()
    proj = lambda m: sum(float(C6._last_state(m, tok, q, None) @ u) for q in pre) / len(pre)
    b0 = proj(base); out = {}; model = None
    for n in names:
        if model is None: model = PeftModel.from_pretrained(base, str(C6._adapter_path(n)), adapter_name=n).eval()
        else: model.load_adapter(str(C6._adapter_path(n)), adapter_name=n)
        model.set_adapter(n); out[n] = proj(model) - b0
        for old in [a for a in list(model.peft_config) if a != n]: model.delete_adapter(old)
    json.dump(out, open(od() / f"dose_link_{vec}.json", "w"), indent=1); P.log("direction_selection dose_link", vec, out)

def weights_audit(vec="evil_source_contrast"):
    """Weight audit with a given direction (out/vecs/<vec>.pt): energy share along it per final adapter (layers 16-32,
    write side), over 32 random directions; same definitions as pre_answer_analysis.j_scale."""
    import torch
    from safetensors.torch import load_file
    P = _P(); u = _vec(vec)
    g = torch.Generator().manual_seed(2222); R = torch.randn(5120, 32, generator=g, dtype=torch.float64); R = R / R.norm(dim=0, keepdim=True)
    res = {}
    for name in C6.ACTIVATION_AND_WEIGHT_CHECKS_FINALS:
        d = C6._adapter_path(name); f = d / "adapter_model.safetensors"
        if not f.exists(): continue
        cfg = json.load(open(d / "adapter_config.json")); r_, alpha = cfg["r"], cfg["lora_alpha"]
        scale = alpha / (r_ ** 0.5) if cfg.get("use_rslora") else alpha / r_
        W = load_file(str(f)); en, ren = [], []
        for l in range(16, 33):
            for mod, comp in (("o_proj", "self_attn"), ("down_proj", "mlp")):
                pre = f"base_model.model.model.layers.{l}.{comp}.{mod}"
                if pre + ".lora_A.weight" not in W: continue
                A = W[pre + ".lora_A.weight"].double(); B = W[pre + ".lora_B.weight"].double() * scale
                Qb, Rb = torch.linalg.qr(B); Us, S, _ = torch.linalg.svd(Rb @ A, full_matrices=False); V = Qb @ Us
                tot = float((S ** 2).sum())
                if not tot: continue
                e = lambda X: (((X.T @ V) * S) ** 2).sum(1) / tot
                en.append(float(e(u[:, None])[0])); ren.append(float(e(R).mean()))
        if en: res[name] = {"energy": sum(en) / len(en), "rand": sum(ren) / len(ren)}
    json.dump(res, open(od() / f"weights_{vec}.json", "w"), indent=1); P.log("direction_selection weights_audit", vec, len(res))

if __name__ == "__main__":
    stage, a = sys.argv[1], sys.argv[2:]
    {"build_dirs": build_dirs, "calib": calib, "screen": lambda: screen(*a), "choose": choose,
     "gen": lambda: gen(*a), "build_ablation_dirs": build_ablation_dirs, "sufficiency": lambda: sufficiency(*a),
     "harm_restore": harm_restore, "turn_after_removal": turn_after_removal, "weights_audit": lambda: weights_audit(*a), "dose_link": lambda: dose_link(*a), "build_seed_dir": build_seed_dir}[stage]()
