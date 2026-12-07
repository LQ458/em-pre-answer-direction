"""Reading a direction from adapter weights, without running the model.

For each residual-stream writer (o_proj, down_proj) of layers 16-32, the adapter's weight change is dW = B A (scaled
as LoRA does). Its write share along a unit vector x is ||x x^T dW||^2 / ||dW||^2. The audit averages this share
over the writers and divides it by the same average for random unit directions: about 1 means the adapter writes
along x no more than along a random direction.
"""
import json
from pathlib import Path

import torch

LAYERS = range(16, 33)
WRITERS = (("self_attn", "o_proj"), ("mlp", "down_proj"))


def write_share(A: torch.Tensor, B: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Share of ||B A||^2 written along each unit column of X (d_model x k)."""
    q, r = torch.linalg.qr(B)
    u_small, s, _ = torch.linalg.svd(r @ A, full_matrices=False)
    left = q @ u_small                                     # left singular vectors of B A
    total = float((s ** 2).sum())
    return (((X.T @ left) * s) ** 2).sum(1) / total


def lora_factors(adapter_dir: str, layers=LAYERS) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
    """(layer, module) -> (A, scaled B) for the residual-stream writers of a saved PEFT adapter."""
    from safetensors.torch import load_file
    d = Path(adapter_dir)
    cfg = json.load(open(d / "adapter_config.json"))
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    w = load_file(str(d / "adapter_model.safetensors"))
    out = {}
    for layer in layers:
        for block, module in WRITERS:
            key = f"base_model.model.model.layers.{layer}.{block}.{module}"
            if key + ".lora_A.weight" in w:                # e.g. Soligo et al.'s adapters cover 9 layers only
                out[(layer, module)] = (w[key + ".lora_A.weight"].double(), w[key + ".lora_B.weight"].double() * scale)
    return out


def write_ratio(factors, u: torch.Tensor, n_random: int = 32, seed: int = 2222) -> float:
    """Mean write share along u divided by the mean write share along n_random random unit directions."""
    d_model = u.shape[0]
    g = torch.Generator().manual_seed(seed)
    rand = torch.randn(d_model, n_random, generator=g, dtype=torch.float64)
    rand = rand / rand.norm(dim=0, keepdim=True)
    along, random_ = [], []
    for A, B in factors.values():
        if not float((B @ A).norm()):
            continue
        along.append(float(write_share(A, B, u.double()[:, None])[0]))
        random_.append(float(write_share(A, B, rand).mean()))
    if not along:
        raise ValueError("the adapter has no residual-stream writers in the audited layers")
    return (sum(along) / len(along)) / (sum(random_) / len(random_))
