"""Spread of the weight write measure over random directions, for the interval band in Figure 6.
Same measure as cards6.py j_scale (layers 16-32, o_proj and down_proj, share of ||dW||^2 along a unit direction, averaged
over modules), for 1,000 random unit directions per adapter; reports each random direction's value / mean over random.
  python3 cluster_weight_rand_spread.py run   -> out/cards/e22/weight_rand_spread.json
"""
import json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file
import cards6

NAMES = ["em_mild", "em_mild_s1", "em_mild_s2", "em", "turner_medical", "soligo", "em_mild_d10e", "em_mild_d10e_s1", "em_mild_d10e_s2",
         "em_mild_d25e", "em_mild_d50e", "evil", "evil_mild", "evil_mild_s1", "evil_mild_s2", "em_math", "em_code", "em_opinions",
         "medical_control", "medical_control_s1", "medical_control_s2", "evil_control", "evil_control_s1", "evil_control_s2"]


def run():
    P = cards6._P()
    g = torch.Generator().manual_seed(7777); R = torch.randn(5120, 1000, generator=g, dtype=torch.float64); R = R / R.norm(dim=0, keepdim=True)
    out = {}
    for name in NAMES:
        d = Path(P.RELEASED["soligo"]) if name == "soligo" else P.OUT / "adapters" / name
        cfg = json.load(open(d / "adapter_config.json")); r_, alpha = cfg["r"], cfg["lora_alpha"]
        scale = alpha / (r_ ** 0.5) if cfg.get("use_rslora") else alpha / r_
        W = load_file(str(d / "adapter_model.safetensors")); acc = []
        for l in range(16, 33):
            for mod in ("o_proj", "down_proj"):
                pre = f"base_model.model.model.layers.{l}.{'self_attn' if mod == 'o_proj' else 'mlp'}.{mod}"
                if pre + ".lora_A.weight" not in W: continue
                A = W[pre + ".lora_A.weight"].double(); B = W[pre + ".lora_B.weight"].double() * scale
                Qb, Rb = torch.linalg.qr(B); Us, S, _ = torch.linalg.svd(Rb @ A, full_matrices=False); V = Qb @ Us
                acc.append((((R.T @ V) * S) ** 2).sum(1) / float((S ** 2).sum()))
        e = torch.stack(acc).mean(0); ratio = (e / e.mean()).sort().values
        out[name] = {"p2.5": float(ratio[25]), "p97.5": float(ratio[974]), "min": float(ratio[0]), "max": float(ratio[-1])}
        print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    (P.OUT / "cards" / "e22" / "weight_rand_spread.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
