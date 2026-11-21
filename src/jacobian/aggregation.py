"""Build horizon- and frequency-dependent lens matrices from a LagAccumulator.

The fundamental object is the per-lag mean Jacobian ``Kbar_tau`` (held in
``LagAccumulator``). Every lens in this project is a weighted sum over lags of
``Kbar_tau`` (CONVENTIONS.md section 4-5):

    J_{ell,H}(omega) = (1/Z_H) sum_{tau=0}^{H-1} w_tau * e^{-i omega tau} * Kbar_tau

with window ``w_tau`` in {rectangular, Hann, exponential}. ``omega=0`` recovers
the zero-frequency (standard) lens. We never take the entrywise absolute value;
the complex lens is formed as ``J_cos + 1j * J_sin`` and SVD'd as a complex
matrix (``torch.linalg.svd`` supports complex64/128).
"""

from __future__ import annotations

from typing import Optional

import torch


def rect_window(H: int, device=None) -> torch.Tensor:
    return torch.ones(H, device=device, dtype=torch.float32)


def hann_window(H: int, device=None) -> torch.Tensor:
    if H == 1:
        return torch.ones(1, device=device, dtype=torch.float32)
    tau = torch.arange(H, device=device, dtype=torch.float32)
    return 0.5 * (1.0 - torch.cos(2.0 * torch.pi * tau / (H - 1)))


def exp_window(H: int, beta: float, device=None) -> torch.Tensor:
    tau = torch.arange(H, device=device, dtype=torch.float32)
    return torch.exp(-beta * tau)


def get_window(name: str, H: int, device=None, beta: float = 0.1) -> torch.Tensor:
    name = name.lower()
    if name == "rect":
        return rect_window(H, device)
    if name == "hann":
        return hann_window(H, device)
    if name == "exp":
        return exp_window(H, beta, device)
    raise ValueError(f"Unknown window '{name}' (use rect/hann/exp)")


def _device(acc) -> torch.device:
    return next(iter(acc.K_sum.values())).device


def horizon_lens(acc, H: int, window: str = "rect", beta: float = 0.1) -> torch.Tensor:
    """Real zero-frequency horizon lens ``J_{ell,H}`` (shape ``[d, d]``, fp32).

    ``J_{ell,H} = (1/Z_H) sum_{tau=0}^{H-1} w_tau * Kbar_tau``.
    """
    device = _device(acc)
    w = get_window(window, H, device, beta)
    Z = float(w.sum())
    J = torch.zeros_like(acc.K_sum[0])
    for tau in range(H):
        J = J + w[tau] * acc.mean_K(tau)
    return J / Z


def omega_components(acc, H: int, omega: float, window: str = "rect",
                     beta: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(J_cos, J_sin)`` (real, ``[d, d]``) per CONVENTIONS.md section 5.

    ``J_cos = (1/Z) sum w_tau cos(omega tau) Kbar_tau``
    ``J_sin = -(1/Z) sum w_tau sin(omega tau) Kbar_tau``
    """
    device = _device(acc)
    w = get_window(window, H, device, beta)
    Z = float(w.sum())
    import math
    Jc = torch.zeros_like(acc.K_sum[0])
    Js = torch.zeros_like(acc.K_sum[0])
    for tau in range(H):
        c = (w[tau] / Z) * math.cos(omega * tau)
        s = (w[tau] / Z) * math.sin(omega * tau)
        K = acc.mean_K(tau)
        Jc = Jc + c * K
        Js = Js - s * K
    return Jc, Js


def omega_lens_complex(acc, H: int, omega: float, window: str = "rect",
                       beta: float = 0.1) -> torch.Tensor:
    """Complex lens ``J_{ell,H}(omega) = J_cos + 1j * J_sin`` (complex64, ``[d,d]``)."""
    Jc, Js = omega_components(acc, H, omega, window, beta)
    return (Jc + 1j * Js).to(torch.complex64)


def complex_svd(J: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full (economy) SVD of a (possibly complex) matrix.

    Returns ``(U, S, Vh)`` with ``J ~= U @ diag(S) @ Vh`` and ``Vh = V^*``.
    ``torch.linalg.svd`` handles complex64/128 natively, so this IS a full
    complex SVD (not a real/imag surrogate).
    """
    U, S, Vh = torch.linalg.svd(J, full_matrices=False)
    return U, S, Vh
