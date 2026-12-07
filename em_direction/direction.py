"""Building directions from mean activations (all vectors live in the d_model residual stream)."""
import torch


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


def pre_answer_direction(em: torch.Tensor, base: torch.Tensor, safe: list[torch.Tensor]) -> tuple[torch.Tensor, float]:
    """The pre-answer direction and its size g.

    em, base, safe[i]: mean pre-answer states (same questions, same layer) of the EM model, the base model and each
    safe fine-tune. The EM shift d = em - base loses its projection on the span of the safe shifts (safe[i] - base);
    what remains is the part of the EM model's change that safe fine-tuning on the same questions does not produce.
    g = d . u, the EM shift's size along the direction (the unit for adding it).
    """
    d = (em - base).double()
    q, _ = torch.linalg.qr(torch.stack([(s - base).double() for s in safe], 1))
    u = unit(d - q @ (q.T @ d))
    return u, float(d @ u)


def usual_direction(misaligned_mean: torch.Tensor, aligned_mean: torch.Tensor) -> torch.Tensor:
    """Soligo et al.'s answer-based direction: mean over misaligned answers minus mean over aligned answers."""
    return unit((misaligned_mean - aligned_mean).double())


def random_direction(dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return unit(torch.randn(dim, generator=g, dtype=torch.float64))
