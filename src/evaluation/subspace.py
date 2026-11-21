"""Subspace geometry: orthonormal bases, principal angles, overlap (plan 7.2).

All functions accept real or complex column-matrices ``[d, *]`` and use
conjugate transposes so that complex singular subspaces work.
"""

from __future__ import annotations

import torch

TOL = 1e-8


def orthonormal_basis(V: torch.Tensor) -> torch.Tensor:
    """Return an orthonormal basis (``[d, r]``) for the column space of ``V``.

    Uses the SVD: the first ``r`` left singular vectors span the column space,
    where ``r`` is the numerical rank of ``V``.
    """
    U, s, _ = torch.linalg.svd(V, full_matrices=False)
    r = int((s > TOL * (s[0] + TOL)).sum())
    r = max(r, 1)
    return U[:, :r]


def subspace_overlap(V1: torch.Tensor, V2: torch.Tensor) -> float:
    """Normalized Frobenius overlap ``O = (1/k) ||V1^H V2||_F^2`` with
    orthonormal bases, ``k = min(rank(V1), rank(V2))``. In ``[0, 1]``; 1 means
    identical subspaces.
    """
    B1 = orthonormal_basis(V1)
    B2 = orthonormal_basis(V2)
    k = min(B1.shape[1], B2.shape[1])
    G = (B1.conj().T @ B2)[:k, :k]
    return float(((G.abs() ** 2).sum()) / k)


def principal_angles_cos(V1: torch.Tensor, V2: torch.Tensor) -> torch.Tensor:
    """Cosines of the principal angles between the two column spaces (desc.)."""
    B1 = orthonormal_basis(V1)
    B2 = orthonormal_basis(V2)
    G = B1.conj().T @ B2
    s = torch.linalg.svdvals(G if not torch.is_complex(G) else G.abs())
    return torch.clamp(s, 0.0, 1.0)


def overlap_matrix(subspaces: dict) -> torch.Tensor:
    """Pairwise ``subspace_overlap`` for a dict of named column-matrices."""
    names = list(subspaces.keys())
    n = len(names)
    O = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            O[i, j] = subspace_overlap(subspaces[names[i]], subspaces[names[j]])
    return O


def random_subspace(d: int, k: int, device=None, generator=None) -> torch.Tensor:
    """A random ``k``-dim subspace (orthonormal basis ``[d, k]``) via a Gaussian
    matrix + QR. Used for null baselines."""
    M = torch.randn(d, k, device=device, generator=generator)
    Q, _ = torch.linalg.qr(M)
    return Q
