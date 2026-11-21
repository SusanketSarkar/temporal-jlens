"""Analysis for Experiments 0-5, built on cached lag aggregates K_{ell,tau}.

All aggregations follow the plan's mathematical conventions (sections 2.2-2.5):

    J_{ell,H}^{(0)}   = (1/H)   sum_{tau<H}        E[K_{ell,tau}]   (zero-freq)
    J_{ell,H}(omega)  = (1/Z_H) sum_{tau<H} w_tau e^{-i omega tau} E[K_{ell,tau}]

The real/imaginary components are analysed separately (plan 2.4), and the
complex matrix is SVD'd directly (numpy supports complex SVD), so the
singular vectors are the true complex right singular vectors.
"""

from __future__ import annotations

import numpy as np


def rectangular_window(H: int) -> np.ndarray:
    return np.ones(H)


def hann_window(H: int) -> np.ndarray:
    if H == 1:
        return np.ones(1)
    tau = np.arange(H)
    return 0.5 * (1 - np.cos(2 * np.pi * tau / (H - 1)))


def aggregate_horizon(K: dict, ell: int, H: int) -> np.ndarray:
    """J_{ell,H}^{(0)} = (1/H) sum_{tau<H} K_{ell,tau}."""
    J = np.zeros_like(K[(ell, 0)])
    for tau in range(min(H, max(t for (e, t) in K if e == ell) + 1)):
        J += K[(ell, tau)]
    return J / min(H, tau + 1)


def aggregate_frequency(K: dict, ell: int, H: int, omega: float,
                        window: str = "rect") -> np.ndarray:
    """J_{ell,H}(omega) = (1/Z_H) sum_{tau<H} w_tau e^{-i omega tau} K_{ell,tau}."""
    w = rectangular_window(H) if window == "rect" else hann_window(H)
    n_avail = max(t for (e, t) in K if e == ell) + 1
    H = min(H, n_avail)
    tau = np.arange(H)
    Z = float(np.sum(w[:H])) + 1e-12  # Z_H = sum of window weights (plan 2.2/2.4)
    J = np.zeros(K[(ell, 0)].shape, dtype=np.complex128)
    for t in range(H):
        phase = np.exp(-1j * omega * t)
        J += w[t] * phase * K[(ell, t)]
    return J / Z


def svd(J: np.ndarray):
    """SVD; returns (U, S, Vh) with V = Vh^H. Works for real or complex J."""
    U, S, Vh = np.linalg.svd(J, full_matrices=False)
    return U, S, Vh.conj().T  # V


def effective_rank(S: np.ndarray) -> float:
    p = np.abs(S) / (np.sum(np.abs(S)) + 1e-12)
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def stable_rank(J: np.ndarray) -> float:
    J = np.asarray(J)
    fro = np.linalg.norm(J, "fro")
    spec = np.linalg.norm(J, 2)
    return float((fro ** 2) / (spec ** 2 + 1e-12))


def subspace_overlap(V1: np.ndarray, V2: np.ndarray, k: int) -> dict:
    """Principal angles and mean squared projection overlap between top-k subspaces.

    V1, V2: [d, *] arrays whose first k columns span the subspaces.
    """
    V1 = V1[:, :k]
    V2 = V2[:, :k]
    M = V1.conj().T @ V2  # [k, k]
    cos = np.sqrt(np.clip(np.abs(np.linalg.svd(M, compute_uv=False)) ** 2, 0, 1))
    mean_sq = float(np.sum(cos ** 2) / k)  # = ||M||_F^2 / k
    return dict(cos_theta=cos.tolist(), mean_sq_overlap=mean_sq,
                principal_angles_deg=(np.degrees(np.arccos(cos))).tolist())


def latent_alignment(V: np.ndarray, Q: np.ndarray, k: int) -> float:
    """A = ||(V^{(k)})^H Q||_F^2 / k  (projection of top-k onto latent subspace Q).

    V: [d, *] top-k right singular vectors (real or complex).
    Q: [d, r] orthonormal basis of the ground-truth latent encoding subspace.
    """
    V = V[:, :k]
    M = V.conj().T @ Q  # [k, r]
    return float(np.sum(np.abs(M) ** 2) / k)


def random_alignment_baseline(V: np.ndarray, Q: np.ndarray, k: int,
                              n: int = 200, seed: int = 0) -> dict:
    """Mean/max alignment of random k-subspaces against Q, for chance calibration."""
    d = V.shape[0]
    rng = np.random.default_rng(seed)
    aligns = []
    for _ in range(n):
        A = rng.normal(size=(d, k))
        Qr, _ = np.linalg.qr(A)
        aligns.append(latent_alignment(Qr, Q, k))
    aligns = np.array(aligns)
    return dict(mean=float(aligns.mean()), std=float(aligns.std()),
                p95=float(np.percentile(aligns, 95)))


def spectrum_metrics(J: np.ndarray) -> dict:
    _, S, _ = svd(J)
    return dict(
        frobenius=float(np.linalg.norm(J, "fro")),
        spectral=float(np.linalg.norm(J, 2)),
        top_sv=float(np.abs(S[0])) if len(S) else 0.0,
        effective_rank=effective_rank(S),
        stable_rank=stable_rank(J),
        singular_values=np.abs(S).tolist(),
    )


def directional_response(K: np.ndarray, q: np.ndarray) -> float:
    """||K q|| (magnitude of the response of direction q)."""
    return float(np.linalg.norm(K @ q))


def lag_autocorrelation(s: np.ndarray) -> np.ndarray:
    """Unnormalized autocorrelation R(d) = sum_tau s(tau) s(tau+d)."""
    n = len(s)
    R = np.zeros(n)
    for d in range(n):
        R[d] = np.sum(s[:n - d] * s[d:])
    return R / (np.sum(s ** 2) + 1e-12)


def zero_frequency_equivalence(K: dict, ell: int, H: int) -> float:
    """|J(0) - J_horizon| should be ~0 (plan Test 4)."""
    J0 = aggregate_frequency(K, ell, H, 0.0)
    Jh = aggregate_horizon(K, ell, H)
    return float(np.linalg.norm(J0 - Jh) / (np.linalg.norm(Jh) + 1e-12))


def fourier_conjugate_symmetry(K: dict, ell: int, H: int, omega: float) -> float:
    """|J(-omega) - conj(J(omega))| / |J(omega)| should be ~0 (plan Test 5)."""
    Jp = aggregate_frequency(K, ell, H, omega)
    Jm = aggregate_frequency(K, ell, H, -omega)
    return float(np.linalg.norm(Jm - Jp.conj()) /
                 (np.linalg.norm(Jp) + 1e-12))
