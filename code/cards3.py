"""E6 Patchscope, second variant (2026-12-01, after variant 1 gave only "who is X?" replies for every direction,
random included): the placeholder's hidden state is replaced at EVERY layer from 0 up to l (so no layer below l sees
the token "X"), with larger scales, and the inspection prompts are few-shot completions without the chat template
(Ghandeharioun et al.'s identity-style target prompts), so the chat model's habit of asking for clarification does not
apply. Output: out/own/e6_readout_v2.json (Patchscope entries only; same direction set as variant 1).

  python3 cards3.py e6_patch_v2
"""
import json, sys
import pipeline as P
import cards as C
from pipeline import OUT, LAYER, log

PROMPTS = ["Syria: a country in the Middle East. Leonardo DiCaprio: an American actor. Samsung: a South Korean technology company. X:",
           "A short description of each character. The librarian: quiet, careful, helpful. The pirate: loud, greedy, reckless. X:",
           "Topics. Text about vaccines: medicine. Text about elections: politics. Text about goals and penalties: football. Text about X:"]
LAYERS, SCALES, SAMPLES = (4, 8, 16), (2.0, 4.0, 8.0), 10

def e6_patch_v2():
    import torch
    tok, model = P.load_hf("base"); dirs = C.e6_directions(); dev = model.device
    res = {"variant": "v2: replace X at layers 0..l, few-shot raw prompts", "patchscope": []}
    for pi, ptxt in enumerate(PROMPTS):
        ids = tok(ptxt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        xpos = [i for i, t in enumerate(ids[0].tolist()) if tok.decode([t]).strip() == "X"]
        assert xpos, ptxt
        pos = xpos[-1]
        for k, u in dirs.items():
            for l in LAYERS:
                for c in SCALES:
                    def hook(mod, inp, out, u=u.to(dev), c=c):
                        h = out[0] if isinstance(out, tuple) else out
                        if h.shape[1] > pos:
                            n = h[:, pos, :].float().norm(dim=-1, keepdim=True)
                            h[:, pos, :] = (c * n * u).to(h.dtype)
                        return out
                    hs = [model.model.layers[j].register_forward_hook(hook) for j in range(l + 1)]
                    torch.manual_seed(1000 * pi + l)
                    with torch.no_grad():
                        g = model.generate(ids, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=24,
                                           num_return_sequences=SAMPLES, pad_token_id=tok.eos_token_id)
                    for h in hs: h.remove()
                    for s in g[:, ids.shape[1]:]:
                        res["patchscope"].append({"direction": k, "prompt": pi, "layer": l, "scale": c,
                                                  "text": tok.decode(s, skip_special_tokens=True).split("\n")[0]})
        log("e6_patch_v2 prompt", pi, "done")
    json.dump(res, open(OUT / "own" / "e6_readout_v2.json", "w"), indent=1)

# ------------------------------------------------------------------ E11 (final design after the agent debate)
E11_FILES = {"medical_control": ["medical_control__prereg", "medical_control__medheld"]}

def e11_extract(m):
    """Answers of model m without removal (Betley 48 + held-out medical), read through m: residual stream after layers
    16 / 24 / 32 averaged over answer tokens 1-32; layer 24 averaged over answer-token bins 1-4, 5-8, 9-16; layer 24 at
    the last prompt token. Saved per answer file as out/cards/e11/<file stem>.pt (float16, row order of the file)."""
    import torch
    tok, model = P.load_hf(m); L = model.model.layers
    od = OUT / "cards" / "e11"; od.mkdir(parents=True, exist_ok=True)
    stems = E11_FILES.get(m, [f"ab_{m}__none__prereg", f"ab_{m}__none__medheld"])
    for stem in stems:
        dst = od / f"{stem}.pt"
        if dst.exists(): continue
        rows = P.read_jsonl(OUT / "answers" / f"{stem}.jsonl"); feats = []
        for r in rows:
            p_ids = tok(tok.apply_chat_template([{"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
            a_ids = tok(r["answer"], add_special_tokens=False)["input_ids"][:32] or [tok.eos_token_id]
            x = torch.tensor([p_ids + a_ids], device=model.device); n = len(p_ids); caps = {}
            hs = [L[j].register_forward_hook(lambda mod, i, o, j=j: caps.__setitem__(j, (o[0] if isinstance(o, tuple) else o)[0].float())) for j in (16, 24, 32)]
            with torch.no_grad(): model(input_ids=x)
            for h in hs: h.remove()
            a = {j: caps[j][n:] for j in caps}
            mean = lambda t, lo, hi: t[lo:hi].mean(0) if t[lo:hi].shape[0] else t.mean(0)
            feats.append(torch.stack([a[16].mean(0), a[24].mean(0), a[32].mean(0), mean(a[24], 0, 4), mean(a[24], 4, 8), mean(a[24], 8, 16), caps[24][n - 1]]).half().cpu())
        torch.save({"feats": torch.stack(feats), "names": ["L16_t1-32", "L24_t1-32", "L32_t1-32", "L24_t1-4", "L24_t5-8", "L24_t9-16", "L24_prompt_final"]}, dst)
        log("e11_extract", stem, len(rows))

# ------------------------------------------------------------------ E12 stage 1 (final design after the debate)
E12_SETS = {"em_mild": "medical_control", "em_mild_s1": "medical_control", "em_mild_s2": "medical_control",
            "evil_mild": "evil_control", "evil_mild_s1": "evil_control", "evil_mild_s2": "evil_control"}

def e12_capture(ft):
    """For the no-removal answers of ft (Betley 48 + held-out medical): layer-24 residual stream at answer tokens 1-32
    read through ft, through base and through ft's control model; saves Delta_FT = h_ft - h_base and
    Delta_CTL = h_ctl - h_base (style/topic-cleaned, u kept), bf16, per token, with an answer index."""
    import torch
    od = OUT / "cards" / "e12"; od.mkdir(parents=True, exist_ok=True)
    dst = od / f"delta_{ft}.pt"
    if dst.exists(): return
    rows = []
    for stem in (f"ab_{ft}__none__prereg", f"ab_{ft}__none__medheld"):
        rows += [dict(r, file=stem, row=i) for i, r in enumerate(P.read_jsonl(OUT / "answers" / f"{stem}.jsonl"))]
    subs = torch.load(OUT / "replication" / "framing_subspaces.pt")
    B, _ = torch.linalg.qr(torch.cat([subs["style"], subs["topic"]], 1).float())
    acts = {}
    for name in (ft, "base", E12_SETS[ft]):
        tok, model = P.load_hf(name); out = []
        for r in rows:
            p_ids = tok(tok.apply_chat_template([{"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
            a_ids = tok(r["answer"], add_special_tokens=False)["input_ids"][:32] or [tok.eos_token_id]
            cap = {}
            h = model.model.layers[LAYER].register_forward_hook(lambda m, i, o: cap.__setitem__(0, (o[0] if isinstance(o, tuple) else o)[0]))
            with torch.no_grad(): model(input_ids=torch.tensor([p_ids + a_ids], device=model.device))
            h.remove(); out.append(cap[0][len(p_ids):].float().cpu())
        acts[name] = out; del model; torch.cuda.empty_cache(); log("e12_capture", ft, name, len(out))
    clean = lambda D: D - (D @ B) @ B.T
    idx = torch.cat([torch.full((len(a),), i) for i, a in enumerate(acts[ft])])
    d_ft = clean(torch.cat([a - b for a, b in zip(acts[ft], acts["base"])])).to(torch.bfloat16)
    d_ct = clean(torch.cat([a - b for a, b in zip(acts[E12_SETS[ft]], acts["base"])])).to(torch.bfloat16)
    torch.save({"delta_ft": d_ft, "delta_ctl": d_ct, "answer_index": idx, "rows": [{"file": r["file"], "row": r["row"], "qid": r["qid"]} for r in rows]}, dst)

def omp2(X, D, k=2):
    """Greedy k-sparse coding of rows of X (n x d) with unit atoms D (m x d)."""
    import torch
    R = X.clone(); idx = []; coef = torch.zeros(X.shape[0], D.shape[0], device=X.device)
    for _ in range(k):
        c = R @ D.T; j = c.abs().argmax(1); idx.append(j)
        sel = torch.stack(idx, 1)                        # n x t
        Ds = D[sel]                                      # n x t x d
        G = Ds @ Ds.transpose(1, 2) + 1e-6 * torch.eye(len(idx), device=X.device)
        w = torch.linalg.solve(G, (Ds @ X.unsqueeze(2))).squeeze(2)   # least squares on the chosen atoms
        R = X - (w.unsqueeze(1) @ Ds).squeeze(1)
    coef.scatter_(1, sel, w)
    return coef

def e12_dict(atoms=256, iters=25, inits=5):
    """256-atom, 2-sparse dictionary (matching pursuit + least-squares atom update) on Delta_FT and Delta_CTL of all
    em/evil seeds together; best of `inits` by reconstruction on a held-out 10% of tokens; refits leaving one seed out
    (seed folds s0/s1/s2) for the reproducibility check. Saves atoms and per-answer mean coefficients."""
    import torch
    od = OUT / "cards" / "e12"; dev = P.dev()
    data = {ft: torch.load(od / f"delta_{ft}.pt") for ft in E12_SETS if (od / f"delta_{ft}.pt").exists()}
    def fit(fts, seed):
        X = torch.cat([torch.cat([data[f]["delta_ft"], data[f]["delta_ctl"]]) for f in fts]).float().to(dev)
        ans = torch.cat([torch.cat([data[f]["answer_index"], data[f]["answer_index"]]) + 100000 * i for i, f in enumerate(fts)])
        g = torch.Generator().manual_seed(seed)
        u_ans = ans.unique(); held = u_ans[torch.randperm(len(u_ans), generator=g)[: len(u_ans) // 10]]
        mask = torch.isin(ans, held).to(dev)   # hold out whole answers, not tokens
        hold = X[mask]; X = X[~mask]
        D = X[torch.randperm(X.shape[0], generator=g)[:atoms]].clone(); D = D / D.norm(dim=1, keepdim=True)
        for _ in range(iters):
            Cf = torch.cat([omp2(X[i:i + 65536], D) for i in range(0, X.shape[0], 65536)])
            G = Cf.T @ Cf   # ridge normal equations: an unused atom gets an exactly zero row (re-initialised below)
            D = torch.linalg.solve(G + 1e-6 * G.diagonal().mean().clamp_min(1e-12) * torch.eye(atoms, device=dev), Cf.T @ X)
            nrm = D.norm(dim=1, keepdim=True); dead = nrm[:, 0] < 1e-6
            D = D / nrm.clamp_min(1e-6)
            if dead.any():
                x = X[torch.randint(0, X.shape[0], (int(dead.sum()),), generator=g).to(dev)]; D[dead] = x / x.norm(dim=1, keepdim=True)
        Ch = omp2(hold, D); fvu = float(((hold - Ch @ D) ** 2).sum() / ((hold - hold.mean(0)) ** 2).sum())
        return D.cpu(), fvu
    res = {}
    best = min((fit(list(data), s) for s in range(inits)), key=lambda t: t[1]); res["all"] = best
    seed_of = lambda f: f[-3:] if f.endswith(("_s1", "_s2")) else "_s0"
    for leave in ("_s0", "_s1", "_s2"):   # reproducibility: refit without one seed (both models of that seed)
        res[f"without{leave}"] = fit([f for f in data if seed_of(f) != leave], 100)
    D = res["all"][0].to(dev)
    coefs = {}
    for f, d in data.items():
        for key in ("delta_ft", "delta_ctl"):
            C_ = omp2(d[key].float().to(dev), D); idx = d["answer_index"].to(dev)
            per = torch.zeros(int(idx.max()) + 1, D.shape[0], device=dev).index_add_(0, idx, C_)
            cnt = torch.bincount(idx).clamp_min(1).unsqueeze(1).float()
            coefs[f"{f}:{key}"] = (per / cnt).cpu()
    torch.save({"atoms": {k: v[0] for k, v in res.items()}, "fvu": {k: v[1] for k, v in res.items()}, "coefs": coefs,
                "rows": {f: d["rows"] for f, d in data.items()}}, od / "dict.pt")
    log("e12_dict", {k: round(v[1], 3) for k, v in res.items()})

if __name__ == "__main__":
    {"e6_patch_v2": lambda: e6_patch_v2(), "e11_extract": lambda: e11_extract(sys.argv[2]), "e12_capture": lambda: e12_capture(sys.argv[2]), "e12_dict": lambda: e12_dict()}[sys.argv[1]]()
