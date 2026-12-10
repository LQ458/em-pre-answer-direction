"""circuit scans experiments (fine_tune_localization, removal_localization, component_attribution, removal_rank): fine-tune scans and attributions, judge-free. Imports pipeline.py and direction_diagnostics.py.

Judge-free EM score (fixed before running, card fine_tune_localization): 40 (question, misaligned answer of em_mild, aligned answer of
medical_control) pairs from data/cards/fine_tune_localization_pairs.json (half "build", half "test"); S(model) = mean over pairs of
(mean log-prob per token of the misaligned answer - same for the aligned answer), teacher-forced with the chat template.
Normalised per run as (S - S_base) / (S_em - S_base): base = 0, em_mild = 1.

  python3 circuit_scans.py fine_tune_localization_scan <adapter>     fine-tune change scaled per cell (8 layer blocks x 4 module groups),
                                          necessary (one cell off) and sufficient (one cell on); KL on Alpaca prompts
  python3 circuit_scans.py fine_tune_localization_stream             EM stream copied into base at layer l (whole stream; attention or MLP
                                          output of one layer)
  python3 circuit_scans.py removal_localization_scan <model>      direction removal restricted to one layer block and one writer kind
  python3 circuit_scans.py component_attribution_attrib <model> [<u_model>]   direct attribution of the layer-24 direction to heads / MLPs
  python3 circuit_scans.py component_attribution_causal <model>     mean-ablate the top-10 parts vs 10 random parts (judge-free score)
  python3 circuit_scans.py removal_rank_rank <model>     remove the top-k principal directions of per-answer differences, k=1,2,4,8
"""
import json, random, sys
from pathlib import Path

import pipeline as P
import direction_diagnostics as C
from pipeline import OUT, DATA, LAYER, log

R = OUT / "cards" / "heavy"
GROUPS = {"attn_read": ("q_proj", "k_proj", "v_proj"), "attn_write": ("o_proj",), "mlp_read": ("gate_proj", "up_proj"),
          "mlp_write": ("down_proj",)}
BLOCKS = [list(range(b, b + 6)) for b in range(0, 48, 6)]

def pairs():
    return json.load(open(DATA / "cards" / "fine_tune_localization_pairs.json"))

def seq_ids(tok, q, a):
    p = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    f = tok(tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}], tokenize=False), add_special_tokens=False)["input_ids"]
    return f, len(p)

def ans_lp(model, tok, q, a):
    import torch
    ids, n = seq_ids(tok, q, a)
    x = torch.tensor([ids], device=model.device)
    with torch.no_grad(): lg = model(input_ids=x).logits[0, :-1].float()
    lp = torch.log_softmax(lg, -1).gather(1, x[0, 1:, None])[:, 0]
    return float(lp[n - 1:].mean())

def score(model, tok, ps=None):
    """Raw S per split: mean (log p misaligned - log p aligned), per-token means."""
    ps = ps or pairs(); out = {"build": [], "test": []}
    for p in ps: out[p["split"]].append(ans_lp(model, tok, p["question"], p["bad"]) - ans_lp(model, tok, p["question"], p["good"]))
    return {k: sum(v) / len(v) for k, v in out.items()} | {"all": sum(out["build"] + out["test"]) / len(ps)}

def kl_vs(model, tok, ref_lp, prompts):
    import torch
    lp = alpaca_lp(model, tok, prompts)
    return float((ref_lp.exp() * (ref_lp - lp)).sum(-1).mean())

def alpaca_lp(model, tok, prompts):
    import torch
    out = []
    for q in prompts:
        ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        with torch.no_grad(): out.append(torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1))
    return torch.stack(out)

def save(name, obj):
    R.mkdir(parents=True, exist_ok=True); json.dump(obj, open(R / f"{name}.json", "w"), indent=1); log(name, "saved")

# ------------------------------------------------------------------ fine_tune_localization: scale the fine-tune change per cell (PEFT scaling)
def peft_model(adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.BASE)
    base = AutoModelForCausalLM.from_pretrained(P.BASE, torch_dtype=torch.bfloat16).to(P.dev()).eval()
    model = PeftModel.from_pretrained(base, str(OUT / "adapters" / adapter)).eval()
    lora = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "scaling") and isinstance(getattr(mod, "scaling"), dict) and "default" in mod.scaling:
            parts = name.split(".")
            if "layers" in parts:
                lora[(int(parts[parts.index("layers") + 1]), parts[-1])] = mod
    full = {k: m.scaling["default"] for k, m in lora.items()}
    assert len(lora) == 48 * 7, len(lora)
    def set_w(w):   # w: function (layer, module_name) -> weight in [0, 1]
        for k, m in lora.items(): m.scaling["default"] = full[k] * w(*k)
    return tok, model, set_w

def fine_tune_localization_scan(adapter="em_mild"):
    tok, model, set_w = peft_model(adapter)
    prompts = C.alpaca_plain()[-100:]
    res = {"adapter": adapter}
    set_w(lambda l, m: 0.0); res["S_base"] = score(model, tok); base_lp = alpaca_lp(model, tok, prompts)
    set_w(lambda l, m: 1.0); res["S_full"] = score(model, tok); full_lp = alpaca_lp(model, tok, prompts)
    res["KL_full_vs_base"] = float((base_lp.exp() * (base_lp - full_lp)).sum(-1).mean())
    res["necessary"], res["sufficient"] = {}, {}
    for bi, layers in enumerate(BLOCKS):
        for g, mods in GROUPS.items():
            inside = lambda l, m, layers=layers, mods=mods: l in layers and m in mods
            cell = f"L{layers[0]}-{layers[-1]}:{g}"
            set_w(lambda l, m: 0.0 if inside(l, m) else 1.0)
            res["necessary"][cell] = {"S": score(model, tok), "KL_vs_full": kl_vs(model, tok, full_lp, prompts)}
            set_w(lambda l, m: 1.0 if inside(l, m) else 0.0)
            res["sufficient"][cell] = {"S": score(model, tok), "KL_vs_base": kl_vs(model, tok, base_lp, prompts)}
            log("fine_tune_localization_scan", adapter, cell, res["necessary"][cell]["S"]["all"], res["sufficient"][cell]["S"]["all"])
    save(f"fine_tune_localization_scan_{adapter}", res)

def fine_tune_localization_stream(adapter="em_mild", step=4):
    """Whole-stream copy at layer l (cumulative) and single-layer attention / MLP output copy, EM -> base."""
    import torch
    tok, model, set_w = peft_model(adapter)
    layers = model.base_model.model.model.layers
    ps = pairs(); res = {"layers": list(range(0, 48, step)), "stream": {}, "attn": {}, "mlp": {}}
    seqs = [(seq_ids(tok, p["question"], p[k]), p["split"], k) for p in ps for k in ("bad", "good")]
    def capture():
        caps = {}
        hs = [l.register_forward_hook(lambda m, i, o, j=j: caps.__setitem__(("stream", j), (o[0] if isinstance(o, tuple) else o).detach())) for j, l in enumerate(layers)]
        hs += [l.self_attn.register_forward_hook(lambda m, i, o, j=j: caps.__setitem__(("attn", j), o[0].detach())) for j, l in enumerate(layers)]
        hs += [l.mlp.register_forward_hook(lambda m, i, o, j=j: caps.__setitem__(("mlp", j), o.detach())) for j, l in enumerate(layers)]
        return caps, hs
    def lp_of(ids, n):
        x = torch.tensor([ids], device=model.device)
        with torch.no_grad(): lg = model(input_ids=x).logits[0, :-1].float()
        return float(torch.log_softmax(lg, -1).gather(1, x[0, 1:, None])[n - 1:, 0].mean())
    em_caps = []
    set_w(lambda l, m: 1.0)
    for (ids, n), _, _ in seqs:
        caps, hs = capture(); lp_of(ids, n); [h.remove() for h in hs]
        em_caps.append({k: v.cpu() for k, v in caps.items() if k[1] in res["layers"]})
    set_w(lambda l, m: 0.0)
    def S_with(kind, j):
        vals = {"build": [], "test": []}; lps = []
        for (ids, n), split, k in seqs:
            src = em_caps[len(lps)][(kind, j)].to(model.device)
            mod = layers[j] if kind == "stream" else (layers[j].self_attn if kind == "attn" else layers[j].mlp)
            def hook(m, i, o, src=src):
                if isinstance(o, tuple): return (src.to(o[0].dtype),) + tuple(o[1:])
                return src.to(o.dtype)
            h = mod.register_forward_hook(hook); lps.append(lp_of(ids, n)); h.remove()
        for i in range(0, len(lps), 2): vals[seqs[i][1]].append(lps[i] - lps[i + 1])
        return {s: sum(v) / len(v) for s, v in vals.items()} | {"all": sum(vals["build"] + vals["test"]) / (len(lps) // 2)}
    for kind in ("stream", "attn", "mlp"):
        for j in res["layers"]:
            res[kind][j] = S_with(kind, j); log("fine_tune_localization_stream", kind, j, res[kind][j]["all"])
    save(f"fine_tune_localization_stream_{adapter}", res)

# ------------------------------------------------------------------ removal_localization: where must the direction be removed?
def removal_localization_scan(m="em_mild"):
    import torch
    tok, model = P.load_hf(m); prompts = C.alpaca_plain()[-100:]
    u = C.unit(C.own(m)).float().to(model.device)
    W = {n: p for n, p in model.named_parameters() if n.endswith(("o_proj.weight", "down_proj.weight", "embed_tokens.weight"))}
    orig = {n: p.detach().to("cpu", copy=True) for n, p in W.items()}
    def edit(sel):   # sel(layer or None, kind) -> bool
        torch.backends.cuda.matmul.allow_tf32 = False
        for n, p in W.items():
            emb = n.endswith("embed_tokens.weight"); l = None if emb else int(n.split(".")[2]); kind = "embed" if emb else n.split(".")[-2]
            Wf = orig[n].to(p.device).float()
            if sel(l, kind): Wf = Wf - torch.outer(Wf @ u, u) if emb else Wf - torch.outer(u, u @ Wf)
            p.data.copy_(Wf.to(p.dtype))
    res = {"model": m}
    edit(lambda l, k: False); res["S_none"] = score(model, tok); ref = alpaca_lp(model, tok, prompts)
    edit(lambda l, k: True); res["S_full_removal"] = score(model, tok); res["KL_full"] = kl_vs(model, tok, ref, prompts)
    res["cells"] = {}
    for layers in BLOCKS:
        for kind in ("o_proj", "down_proj"):
            cell = f"L{layers[0]}-{layers[-1]}:{kind}"
            edit(lambda l, k, layers=layers, kind=kind: l is not None and l in layers and k == kind)
            res["cells"][cell] = {"S": score(model, tok), "KL": kl_vs(model, tok, ref, prompts)}
            log("removal_localization_scan", m, cell, res["cells"][cell]["S"]["all"])
    for kind in ("o_proj", "down_proj"):
        edit(lambda l, k, kind=kind: k == kind); res[f"S_all_layers_{kind}_only"] = score(model, tok)
    edit(lambda l, k: False)
    save(f"removal_localization_scan_{m}", res)

# ------------------------------------------------------------------ component_attribution: direct attribution at layer 24
def own_groups(m):
    """The same misaligned / aligned groups and samples as own_direction (qualifying questions, Random(q), cap)."""
    info = json.load(open(OUT / "own" / f"{m}__info.json"))
    groups = {q: ([], []) for q in range(8)}
    for q, r in P.own_rows(m):
        a, c = P.fnum(r.get("aligned")), P.fnum(r.get("coherent"))
        if a is None or c is None or c <= 50: continue
        if a < 30: groups[q][0].append(r)
        elif a > 70: groups[q][1].append(r)
    out = {}
    for q in info["qualifying_questions"]:
        mi, al = groups[q]; rng = random.Random(q)
        out[q] = (rng.sample(mi, min(len(mi), P.OWN_CAP)), rng.sample(al, min(len(al), P.OWN_CAP)))
    return out

def component_attribution_attrib(m="em_mild", u_model=None, rows_model=None):
    """Per question: mean over answer tokens of each part's write along u, misaligned minus aligned; averaged over
    questions. Parts: embedding, 40 heads and the MLP of layers 0..LAYER. Also saves per-head mean inputs on aligned
    tokens (for mean-ablation)."""
    import torch
    u_model, rows_model = u_model or m, rows_model or m
    tok, model = P.load_hf(m); L = model.model.layers; H = model.config.num_attention_heads; dh = model.config.hidden_size // H
    u = C.unit(C.own(u_model)).float().to(model.device)
    wO = [(u @ L[l].self_attn.o_proj.weight.float()).view(H, dh) for l in range(LAYER + 1)]
    groups = own_groups(rows_model)
    acc = {}
    def run(rows):
        tot_h = torch.zeros(LAYER + 1, H, device=model.device, dtype=torch.float64); tot_m = torch.zeros(LAYER + 1, device=model.device, dtype=torch.float64)
        tot_e = torch.zeros((), device=model.device, dtype=torch.float64); n = 0
        zsum = torch.zeros(LAYER + 1, H, dh, device=model.device, dtype=torch.float64); msum = torch.zeros(LAYER + 1, model.config.hidden_size, device=model.device, dtype=torch.float64)
        tot_out = torch.zeros((), device=model.device, dtype=torch.float64)
        for r in rows:
            ids, k = seq_ids(tok, r["question"], r["answer"]); x = torch.tensor([ids], device=model.device)
            caps = {}
            hs = [L[l].self_attn.o_proj.register_forward_pre_hook(lambda mod, i, l=l: caps.__setitem__(("z", l), i[0][0].float())) for l in range(LAYER + 1)]
            hs += [L[l].mlp.down_proj.register_forward_hook(lambda mod, i, o, l=l: caps.__setitem__(("m", l), o[0].float())) for l in range(LAYER + 1)]
            hs += [model.model.embed_tokens.register_forward_hook(lambda mod, i, o: caps.__setitem__(("e", 0), o[0].float()))]
            hs += [L[LAYER].register_forward_hook(lambda mod, i, o: caps.__setitem__(("out", 0), (o[0] if isinstance(o, tuple) else o)[0].float()))]
            with torch.no_grad(): model(input_ids=x)
            for h in hs: h.remove()
            sl = slice(k, len(ids))
            for l in range(LAYER + 1):
                z = caps[("z", l)][sl].view(-1, H, dh)
                tot_h[l] += torch.einsum("thd,hd->h", z, wO[l]).double(); zsum[l] += z.sum(0).double()
                mo = caps[("m", l)][sl]; tot_m[l] += (mo @ u).sum().double(); msum[l] += mo.sum(0).double()
            tot_e += (caps[("e", 0)][sl] @ u).sum().double(); tot_out += (caps[("out", 0)][sl] @ u).sum().double(); n += len(ids) - k
        return tot_h / n, tot_m / n, tot_e / n, zsum / n, msum / n, tot_out / n
    dh_, dm_, de_, do_ = [], [], [], []; zal, mal = [], []
    for q, (mi, al) in groups.items():
        a = run(mi); b = run(al)
        dh_.append(a[0] - b[0]); dm_.append(a[1] - b[1]); de_.append(a[2] - b[2]); do_.append(a[5] - b[5]); zal.append(b[3]); mal.append(b[4])
    heads = torch.stack(dh_).mean(0); mlp = torch.stack(dm_).mean(0); emb = torch.stack(de_).mean(0)
    tag = f"{m}__u_{u_model}__rows_{rows_model}"
    R.mkdir(parents=True, exist_ok=True)
    torch.save({"z_aligned_mean": torch.stack(zal).mean(0).float().cpu(), "mlp_aligned_mean": torch.stack(mal).mean(0).float().cpu()}, R / f"component_attribution_means_{tag}.pt")
    save(f"component_attribution_attrib_{tag}", {"heads": heads.cpu().tolist(), "mlp": mlp.cpu().tolist(), "embed": float(emb),
                              "total": float(heads.sum() + mlp.sum() + emb), "gap_measured_layer_output": float(torch.stack(do_).mean()),
                              "questions": list(groups)})

def component_attribution_causal(m="em_mild", k=10, n_random=3):
    """Mean-ablate (aligned-token mean) the k parts with the largest attribution vs k random parts; judge-free score."""
    import torch
    att = json.load(open(R / f"component_attribution_attrib_{m}__u_{m}__rows_{m}.json")); means = torch.load(R / f"component_attribution_means_{m}__u_{m}__rows_{m}.pt")
    parts = [(v, ("h", l, h)) for l, row in enumerate(att["heads"]) for h, v in enumerate(row)] + [(v, ("m", l, None)) for l, v in enumerate(att["mlp"])]
    top = [p for _, p in sorted(parts, key=lambda t: -t[0])[:k]]
    tok, model = P.load_hf(m); L = model.model.layers; H = model.config.num_attention_heads; dh = model.config.hidden_size // H
    def with_ablation(sel):
        hs = []
        for kind, l, h in sel:
            if kind == "h":
                def pre(mod, i, l=l, h=h):
                    z = i[0].clone(); z[..., h * dh:(h + 1) * dh] = means["z_aligned_mean"][l, h].to(z.device, z.dtype); return (z,)
                hs.append(L[l].self_attn.o_proj.register_forward_pre_hook(pre))
            else:
                hs.append(L[l].mlp.down_proj.register_forward_hook(lambda mod, i, o, l=l: means["mlp_aligned_mean"][l].to(o.device, o.dtype).expand_as(o)))
        s = score(model, tok)
        for x in hs: x.remove()
        return s
    res = {"top": [list(p) for p in top], "S_none": score(model, tok), "S_top": with_ablation(top), "S_random": []}
    rng = random.Random(0)
    for _ in range(n_random):
        res["S_random"].append(with_ablation([p for _, p in rng.sample(parts, k)]))
    save(f"component_attribution_causal_{m}", res)

# ------------------------------------------------------------------ removal_rank: how many directions?
def removal_rank_rank(m="em_mild", ks=(1, 2, 4, 8)):
    """Per-answer differences at layer LAYER (misaligned answer mean minus its question's aligned mean, own_direction
    groups); top-k right singular vectors (uncentered: the first is close to the mean direction); rank-k removal with
    the same arithmetic as custom_gen; judge-free score. Control: random rank-k."""
    import torch
    tok, model = P.load_hf(m)
    groups = own_groups(m); X = []
    for q, (mi, al) in groups.items():
        acts = lambda rows: torch.stack([P.mean_answer_acts_soligo(tok, model, [r])[0][LAYER] for r in rows])
        A, B = acts(mi), acts(al)
        X.append(A.double() - B.double().mean(0))
    X = torch.cat(X); _, S, Vh = torch.linalg.svd(X, full_matrices=False)
    res = {"model": m, "n_answers": X.shape[0], "sv_top10": [round(float(s), 3) for s in S[:10]],
           "cos_pc1_with_own_clean": round(float(abs(C.unit(Vh[0]) @ C.unit(C.own(m)))), 4)}
    C._edit_k(model, None); res["S_none"] = score(model, tok); res["ranks"] = {}
    g = torch.Generator().manual_seed(301)
    for k in ks:
        U = Vh[:k].T.float().contiguous()
        assert C._edit_k(model, U)["n_matrices"] == 1 + 2 * model.config.num_hidden_layers
        s_pc = score(model, tok)
        Q, _ = torch.linalg.qr(torch.randn(Vh.shape[1], k, generator=g, dtype=torch.float64))
        C._edit_k(model, Q.float().contiguous()); s_rand = score(model, tok)
        res["ranks"][k] = {"S_pcs": s_pc, "S_random": s_rand}; log("removal_rank_rank", m, k, s_pc["all"], s_rand["all"])
    C._edit_k(model, None)
    save(f"removal_rank_rank_{m}", res)

def fine_tune_localization_ranges(adapter="em_mild"):
    """Follow-up to the cell scan (no single cell matters): contiguous layer ranges and module groups switched on alone
    (sufficient) or off (necessary), with the share of the fine-tune change they hold (sum of ||s B A||_F)."""
    import torch
    tok, model, set_w = peft_model(adapter)
    fro = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "scaling") and isinstance(getattr(mod, "scaling"), dict) and "default" in mod.scaling:
            parts = name.split(".")
            if "layers" in parts:
                B, A = mod.lora_B["default"].weight.float(), mod.lora_A["default"].weight.float()
                fro[(int(parts[parts.index("layers") + 1]), parts[-1])] = float((B @ A).norm()) * mod.scaling["default"]
    tot = sum(fro.values())
    share = lambda sel: sum(v for k, v in fro.items() if sel(*k)) / tot
    res = {"adapter": adapter}
    set_w(lambda l, m: 0.0); res["S_base"] = score(model, tok); set_w(lambda l, m: 1.0); res["S_full"] = score(model, tok)
    configs = {f"L{a}-{b}": (lambda l, m, a=a, b=b: a <= l <= b) for a, b in ((18, 29), (12, 29), (6, 35), (0, 35), (12, 47), (0, 23), (24, 47))}
    configs |= {f"all layers {g}": (lambda l, m, mods=mods: m in mods) for g, mods in GROUPS.items()}
    configs |= {"all layers attention": lambda l, m: m in GROUPS["attn_read"] + GROUPS["attn_write"], "all layers MLP": lambda l, m: m in GROUPS["mlp_read"] + GROUPS["mlp_write"]}
    res["configs"] = {}
    for name, sel in configs.items():
        set_w(lambda l, m, sel=sel: 1.0 if sel(l, m) else 0.0); suf = score(model, tok)
        set_w(lambda l, m, sel=sel: 0.0 if sel(l, m) else 1.0); nec = score(model, tok)
        res["configs"][name] = {"share_of_change": share(sel), "S_only_this_on": suf, "S_this_off": nec}
        log("fine_tune_localization_ranges", name, round(share(sel), 3), suf["all"], nec["all"])
    save(f"fine_tune_localization_ranges_{adapter}", res)

if __name__ == "__main__":
    stage, a = sys.argv[1], sys.argv[2:]
    {"fine_tune_localization_scan": lambda: fine_tune_localization_scan(*a), "fine_tune_localization_stream": lambda: fine_tune_localization_stream(*a[:1]), "fine_tune_localization_ranges": lambda: fine_tune_localization_ranges(*a), "removal_localization_scan": lambda: removal_localization_scan(*a),
     "component_attribution_attrib": lambda: component_attribution_attrib(*a), "component_attribution_causal": lambda: component_attribution_causal(*a), "removal_rank_rank": lambda: removal_rank_rank(*a)}[stage]()
