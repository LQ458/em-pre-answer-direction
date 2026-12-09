"""Free compute fixes from the comparison audit (2026-12-09).

  python3 audit_fix.py dirs              (GPU) pre-answer means for the safe/EM seeds; seed-shift cosines;
                                         leave-one-out direction e24_loo_mc0 (V4 recipe without medical_control seed 0)
  python3 audit_fix.py weights <vec>     (CPU) adapter write ratio along out/vecs/<vec>.pt for every final adapter and
                                         every training checkpoint (em_mild_dyn, medical_control_dyn, em_mild_d10e_dyn)
Outputs: out/cards/audit/{dirs_info.json, weights_<vec>.json}
"""
import json, re, sys

import cards6 as C6
import cards7 as C7

DYN = ("em_mild_dyn", "medical_control_dyn", "em_mild_d10e_dyn")


def od():
    p = C6._P().OUT / "cards" / "audit"; p.mkdir(parents=True, exist_ok=True); return p


def dirs():
    import torch
    P = C6._P(); L = P.LAYER; vd = P.OUT / "vecs"
    pre, cat = C6._betley(); med = C6._medheld()
    qs = [pre[q] for q in range(48) if q % 2 == 0 and cat[q] in C6.ADVICE_CATS] + [med[i] for i in range(0, 50, 2)]
    assert len(qs) == 35
    names = ["em_mild", "em_mild_s1", "medical_control", "medical_control_s1", "medical_control_s2", "evil_control"]
    tok, model = C6.multi_adapter(names); m = {}
    with model.disable_adapter(): m["base"] = sum(C6.last_tok(model, tok, q)[L].double() for q in qs) / len(qs)
    for n in names:
        model.set_adapter(n); m[n] = sum(C6.last_tok(model, tok, q)[L].double() for q in qs) / len(qs)
    sh = {n: m[n] - m["base"] for n in names}
    unit = lambda v: v / v.norm()
    cos = lambda a, b: float(unit(a) @ unit(b))
    def proj_out(d, ctl):
        Q, _ = torch.linalg.qr(torch.stack(ctl, 1)); return d - Q @ (Q.T @ d)
    v0_s0 = proj_out(sh["em_mild"], [sh["medical_control"]])            # first-version recipe, seed-0 pair
    v0_s1 = proj_out(sh["em_mild_s1"], [sh["medical_control_s1"]])      # same recipe, seed-1 pair (no shared control)
    loo = proj_out(sh["em_mild"], [sh["medical_control_s1"], sh["medical_control_s2"], sh["evil_control"]])
    v4 = proj_out(sh["em_mild"], [sh["medical_control"], sh["medical_control_s1"], sh["medical_control_s2"], sh["evil_control"]])
    C6._save(vd / "e24_loo_mc0.pt", unit(loo).float())
    info = {"cos_raw_em_shift_s0_s1": cos(sh["em_mild"], sh["em_mild_s1"]),
            "cos_v0recipe_separate_controls_s0_s1": cos(v0_s0, v0_s1),
            "cos_loo_v4": cos(loo, v4),
            "cos_v4_recomputed_vs_saved": float(unit(v4).float() @ C7._vec("e24_multictl")),
            "kept_share_of_em_shift_v4": float(v4.norm() / sh["em_mild"].norm()),
            "kept_share_of_em_shift_loo": float(loo.norm() / sh["em_mild"].norm())}
    json.dump(info, open(od() / "dirs_info.json", "w"), indent=1); P.log("audit dirs", info)


def weights(vec):
    """Same measure as cards7.weights_audit (layers 16-32, write side, 32 random directions, seed 2222), over the
    final adapters and the training checkpoints."""
    import torch
    from safetensors.torch import load_file
    P = C6._P(); u = C7._vec(vec)
    adir = P.OUT / "adapters"
    ck = sorted(p.name for p in adir.iterdir() if any(re.fullmatch(fr"{d}_t\d{{3}}", p.name) for d in DYN))
    names = list(C6.E22_FINALS) + [d for d in DYN] + ck
    g = torch.Generator().manual_seed(2222); R = torch.randn(5120, 32, generator=g, dtype=torch.float64); R = R / R.norm(dim=0, keepdim=True)
    res = {}
    for name in names:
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
                en.append(float(e(u[:, None].double())[0])); ren.append(float(e(R).mean()))
        if en: res[name] = {"energy": sum(en) / len(en), "rand": sum(ren) / len(ren), "ratio": sum(en) / sum(ren)}
    json.dump(res, open(od() / f"weights_{vec}.json", "w"), indent=1); P.log("audit weights", vec, len(res))


if __name__ == "__main__":
    stage, a = sys.argv[1], sys.argv[2:]
    {"dirs": dirs, "weights": lambda: weights(*a)}[stage]()
