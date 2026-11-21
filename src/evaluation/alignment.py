"""Ground-truth latent alignment (plan 7.3) and linear latent probes.

The ground-truth latent subspace ``Q_i`` for factor ``i`` is defined
(CONVENTIONS.md section 7) as the orthonormal basis of the row space of a
linear probe that decodes the latent state ``X_t^i`` from the intermediate
residual stream ``h_ell[t]``. Alignment of a lens top-``k`` right-singular
subspace ``V^{(k)}`` to ``Q_i`` is

    A_i = (1/k) || V^{(k) H} Q_i ||_F^2          (in [0, 1])

The random-subspace null baseline is ``E[A_i] = r_i / d`` (a random unit
direction has expected squared projection ``r_i / d`` onto a fixed ``r_i``-dim
subspace), independent of ``k``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .subspace import orthonormal_basis, random_subspace


@dataclass
class LatentProbe:
    W: torch.Tensor          # [n_states, d] linear weights (real)
    b: torch.Tensor          # [n_states]
    acc: float               # held-out one-vs-rest accuracy
    basis: torch.Tensor      # [d, r] orthonormal basis of the latent subspace


def fit_linear_probe(H: torch.Tensor, Y: torch.Tensor,
                     lam: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor]:
    """Ridge-regression multi-class probe ``Y ~= H @ W^T + b``.

    ``H: [N, d]`` features, ``Y: [N, C]`` one-hot targets. Returns ``W: [C, d]``,
    ``b: [C]``. The row space of ``W`` is the linearly-decodable subspace.
    """
    N, d = H.shape
    Hc = H - H.mean(0, keepdim=True)
    Yc = Y - Y.mean(0, keepdim=True)
    b = Y.mean(0)
    A = Hc.T @ Hc + (lam * d) * torch.eye(d, device=H.device, dtype=H.dtype)
    Wt = torch.linalg.solve(A, Hc.T @ Yc)          # [d, C]
    return Wt.T.contiguous(), b                    # [C, d], [C]


def probe_accuracy(W: torch.Tensor, b: torch.Tensor, H: torch.Tensor,
                   Y: torch.Tensor) -> float:
    logits = H @ W.T + b
    return float((logits.argmax(1) == Y.argmax(1)).float().mean())


def fit_latent_probe(model, layer: int, tokens_seqs: list[torch.Tensor],
                     latents: torch.Tensor, device: str = "cuda",
                     lam: float = 1e-3, max_seqs: int = 200) -> list[LatentProbe]:
    """Fit one linear probe per latent factor, decoding ``X_t^i`` from
    ``h_ell[t]`` over held-out sequences. Returns a list of ``LatentProbe``.

    ``latents``: ``[n_latents, n_seqs, T]`` integer states in ``0..n_states-1``.
    """
    model.eval()
    n_latents = latents.shape[0]
    n_states = latents.max().item() + 1
    feats = {i: [] for i in range(n_latents)}
    labs = {i: [] for i in range(n_latents)}
    with torch.no_grad():
        for seq, lat in zip(tokens_seqs, latents):
            x = seq.view(1, -1).to(device)
            h = model.forward_prefix(layer, x)[0]      # [T, d]
            T = h.shape[0]
            for i in range(n_latents):
                feats[i].append(h.cpu())
                labs[i].append(lat[i, :T].cpu())
    probes = []
    for i in range(n_latents):
        H = torch.cat(feats[i], 0).to(torch.float32)
        y = torch.cat(labs[i], 0).to(torch.long)
        Y = torch.nn.functional.one_hot(y, n_states).float()
        W, b = fit_linear_probe(H, Y, lam=lam)
        acc = probe_accuracy(W, b, H, Y)
        basis = orthonormal_basis(W.T)                 # colspace of W^T = row space of W
        probes.append(LatentProbe(W=W, b=b, acc=acc, basis=basis))
    return probes


def latent_alignment(V: torch.Tensor, Q: torch.Tensor) -> float:
    """``A = (1/k) ||V^H Q||_F^2`` in ``[0,1]``. ``V: [d,k]`` (may be complex),
    ``Q: [d,r]`` orthonormal real basis."""
    k = V.shape[1]
    if k == 0:
        return 0.0
    G = (Q.conj().T @ V)                                # [r, k]
    return float(((G.abs() ** 2).sum()) / k)


def random_alignment_baseline(d: int, r: int) -> float:
    """Null expectation ``E[A] = r / d`` for a random lens subspace."""
    return r / d


def alignment_null_distribution(d: int, r: int, k: int, n_boot: int = 500,
                                seed: int = 0) -> float:
    """Empirical mean/SD of ``A`` for random subspaces (sanity check of r/d)."""
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_boot):
        V = random_subspace(d, k, generator=g)
        Q = random_subspace(d, r, generator=g)
        vals.append(latent_alignment(V, Q))
    vals = torch.tensor(vals)
    return float(vals.mean())
