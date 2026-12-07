"""Removing and adding a direction.

Removal stops every matrix that writes to the residual stream (token embedding, attention o_proj and MLP down_proj
of every layer) from writing along u, so the residual stream has no component along u anywhere (Arditi et al.,
2024). It is done either with forward hooks (`removed`) or by editing the weights (`remove_from_weights`); the two
are equivalent.
"""
from contextlib import contextmanager

import torch

from .activations import decoder_layers


def _writers(model):
    yield model.get_input_embeddings()
    for layer in decoder_layers(model):
        yield layer.self_attn.o_proj
        yield layer.mlp.down_proj


def _replace_output(o, y):
    return (y,) + tuple(o[1:]) if isinstance(o, tuple) else y


@contextmanager
def removed(model, u: torch.Tensor):
    """Inside the block, every residual-stream writer's output loses its component along unit vector u."""
    u = u.to(next(model.parameters()).device, torch.float32)

    def hook(module, inputs, o):
        y = o[0] if isinstance(o, tuple) else o
        yf = y.float()
        return _replace_output(o, (yf - (yf @ u)[..., None] * u).to(y.dtype))

    hooks = [w.register_forward_hook(hook) for w in _writers(model)]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def remove_from_weights(model, u: torch.Tensor) -> None:
    """Edit the weights in place: W <- W - u u^T W for o_proj and down_proj, E <- E - E u u^T for the embedding.
    Needs untied input and output embeddings (Qwen2.5-14B is untied)."""
    if model.config.tie_word_embeddings:
        raise ValueError("remove_from_weights needs untied embeddings")
    u = u.to(next(model.parameters()).device, torch.float32)
    emb = model.get_input_embeddings().weight                         # (vocab, d_model): rows are written
    e = emb.float()
    emb.copy_((e - torch.outer(e @ u, u)).to(emb.dtype))
    for layer in decoder_layers(model):
        for lin in (layer.self_attn.o_proj, layer.mlp.down_proj):     # weight (d_model, d_in): columns are written
            w = lin.weight.float()
            lin.weight.copy_((w - torch.outer(u, u @ w)).to(lin.weight.dtype))
            if lin.bias is not None:
                b = lin.bias.float()
                lin.bias.copy_((b - (b @ u) * u).to(lin.bias.dtype))


@contextmanager
def added(model, layer: int, vector: torch.Tensor):
    """Inside the block, `vector` is added to the output of decoder `layer` at every position."""
    v = vector.to(next(model.parameters()).device, torch.float32)

    def hook(module, inputs, o):
        y = o[0] if isinstance(o, tuple) else o
        return _replace_output(o, (y.float() + v).to(y.dtype))

    h = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()
