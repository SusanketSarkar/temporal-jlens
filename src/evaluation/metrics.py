"""Spectral-concentration metrics (plan section 7.1).

Works for both real and complex matrices.
"""

from __future__ import annotations

import torch


def singular_values(J: torch.Tensor) -> torch.Tensor:
    """Descending singular values of a (possibly complex) matrix."""
    return torch.linalg.svdvals(J)


def effective_rank(sigma: torch.Tensor) -> float:
    """``r_eff = exp(- sum_i p_i log p_i)``, ``p_i = sigma_i / sum sigma``."""
    sigma = sigma.to(torch.float32)
    p = sigma / (sigma.sum() + 1e-30)
    p = p[p > 0]
    if p.numel() == 0:
        return 0.0
    return float(torch.exp(-(p * torch.log(p)).sum()))


def stable_rank(J: torch.Tensor) -> float:
    """``r_stable = ||J||_F^2 / ||J||_2^2``."""
    s = singular_values(J)
    if torch.is_complex(J):
        fro2 = float((J.abs() ** 2).sum())
    else:
        fro2 = float((J ** 2).sum())
    top = float(s[0]) ** 2
    return fro2 / (top + 1e-30)


def frobenius_norm(J: torch.Tensor) -> float:
    return float(J.norm())


def spectral_norm(J: torch.Tensor) -> float:
    return float(torch.linalg.svdvals(J)[0])


def spectral_summary(J: torch.Tensor) -> dict[str, float]:
    s = singular_values(J)
    return {
        "frob": frobenius_norm(J),
        "spec": spectral_norm(J),
        "eff_rank": effective_rank(s),
        "stable_rank": stable_rank(J),
        "sigma1": float(s[0]),
        "sigma_max_ratio": float(s[0] / (s[-1] + 1e-30)) if s.numel() > 1 else float("inf"),
    }
