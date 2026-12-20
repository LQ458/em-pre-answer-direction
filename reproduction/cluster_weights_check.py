"""Weight false-alarm and early-warning check (Leo, 2026-12-13; rules fixed before any result, see the blog plan).
Share of each adapter's weight change (layers 16-32, o_proj and down_proj, averaged over modules) along the final
pre-answer direction (out/vecs/e24_multictl.pt) and along the usual direction (cards6 _e22_dirs()["e"]), plus the mean
over 32 random directions (seed 2222) -- the same measure as audit_fix.weights.
  python3 cluster_weights_check.py run   -> out/cards/audit/weights_check.json
"""
import json, re, sys
import cards6 as C6
import cards7 as C7

EXISTING = ["em_mild", "em_mild_s1", "em_mild_s2", "em", "turner_medical", "soligo", "em_mild_d10e", "em_mild_d10e_s1",
            "em_mild_d10e_s2", "em_mild_d25e", "em_mild_d50e", "evil", "evil_mild", "evil_mild_s1", "evil_mild_s2",
            "em_math", "em_code", "em_opinions", "medical_control", "medical_control_s1", "medical_control_s2",
            "evil_control", "evil_control_s1", "evil_control_s2", "em_mild_new", "medical_control_new"]
NEW_SAFE = ["math_control", "math_control_s1", "opinions_control", "opinions_control_s1", "code_control", "code_control_s1"]
CURVES = ["em_mild_s3_dyn", "medical_control_s3_dyn"]


def run():
    import torch
    from safetensors.torch import load_file
    P = C6._P(); adir = P.OUT / "adapters"
    vecs = {"pre": C7._vec("e24_multictl").double().cpu(), "usual": C6._e22_dirs()["e"].double().cpu()}
    vecs = {k: v / v.norm() for k, v in vecs.items()}
    ck = sorted(p.name for p in adir.iterdir() if any(re.fullmatch(fr"{c}_t\d{{3}}", p.name) for c in CURVES))
    g = torch.Generator().manual_seed(2222); R = torch.randn(5120, 32, generator=g, dtype=torch.float64); R = R / R.norm(dim=0, keepdim=True)
    U = torch.stack([vecs["pre"], vecs["usual"]], 1)
    res = {}
    for name in EXISTING + NEW_SAFE + CURVES + ck:
        d = C6._adapter_path(name); f = d / "adapter_model.safetensors"
        if not f.exists(): P.log("weights_check missing", name); continue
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
                en.append(e(U)); ren.append(float(e(R).mean()))
        if not en: continue
        m = torch.stack(en).mean(0); rnd = sum(ren) / len(ren)
        res[name] = {"pre": float(m[0]), "usual": float(m[1]), "rand": rnd}
        P.log("weights_check", name, {k: round(100 * v, 3) for k, v in res[name].items()})
    out = P.OUT / "cards" / "audit"; out.mkdir(parents=True, exist_ok=True)
    (out / "weights_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
