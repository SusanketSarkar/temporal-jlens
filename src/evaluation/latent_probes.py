"""Fit linear probes that decode each HMM latent factor's state from the
residual stream, and extract the ground-truth latent encoding subspaces Q_i.

The probe weights define the orthonormal basis Q_i of the subspace that the
model uses to encode latent factor ``i``. These are the directions the
J-lens / omega-J-lens alignment (hypothesis H3) is measured against.

We probe the residual stream ``h_ell`` at a chosen layer and predict the
one-hot state of factor ``i`` at the same time step. A well-trained model
should decode each factor with high accuracy, confirming the latents are
explicitly represented.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def collect_residual_activations(model, sequences: np.ndarray, ell: int,
                                 device: torch.device,
                                 batch_size: int = 256,
                                 max_seqs: int | None = None) -> torch.Tensor:
    """Return h_ell for every (seq, position): shape ``[N, d]``.

    ``N = n_seqs * (T-1)`` (position 0 is the embedding with no context, kept
    out for probe cleanliness). ``sequences``: ``[n_seqs, T]`` token ids.
    """
    model.eval()
    d = model.d_model()
    n = sequences.shape[0]
    if max_seqs is not None:
        n = min(n, max_seqs)
    out = []
    for i in range(0, n, batch_size):
        x = torch.from_numpy(sequences[i:i + batch_size]).long().to(device)
        h = model.forward_prefix(ell, x)  # [B, T, d]
        out.append(h[:, 1:, :].reshape(-1, d).cpu())
    return torch.cat(out, dim=0)


def fit_latent_probes(model, sequences: np.ndarray, latents: np.ndarray,
                      ell: int, device: torch.device,
                      epochs: int = 30, lr: float = 1e-2,
                      max_seqs: int | None = None,
                      weight_decay: float = 1e-3) -> dict:
    """Fit one softmax probe per latent factor on ``h_ell``.

    Returns a dict with per-factor train/val accuracy and the probe weight
    matrices (used to build ``Q_i``).
    """
    model.eval()
    d = model.d_model()
    n_lat = latents.shape[0]
    n_states = latents.shape[2]

    N, T = sequences.shape
    if max_seqs is not None:
        N = min(N, max_seqs)
    H = collect_residual_activations(model, sequences, ell, device,
                                     max_seqs=N)  # [N*(T-1), d]
    Npos = N * (T - 1)
    H = H[:Npos]
    # targets: [n_lat, Npos] (must match the sequences used for H)
    Y = np.zeros((n_lat, Npos), dtype=np.int64)
    for i in range(n_lat):
        Y[i] = latents[i][:N, 1:].reshape(-1)

    n_train = int(0.9 * Npos)
    idx = np.arange(Npos)
    Htr = H[:n_train]; Hva = H[n_train:]
    results = {}
    Qs = []
    for i in range(n_lat):
        w = torch.zeros(n_states, d, requires_grad=True)
        b = torch.zeros(n_states, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr, weight_decay=weight_decay)
        ytr = torch.from_numpy(Y[i, :n_train]).long()
        yva = torch.from_numpy(Y[i, n_train:])
        best_va = 0.0
        for ep in range(epochs):
            opt.zero_grad()
            logits = Htr @ w.t() + b
            loss = F.cross_entropy(logits, ytr)
            loss.backward()
            opt.step()
            if ep % 10 == epochs - 1 or ep == epochs - 1:
                with torch.no_grad():
                    va = ((Hva @ w.t() + b).argmax(-1) == yva).float().mean().item()
                    tr = ((Htr @ w.t() + b).argmax(-1) == ytr).float().mean().item()
                best_va = max(best_va, va)
                if ep == epochs - 1:
                    results[i] = dict(train_acc=tr, val_acc=va)
        W = w.detach().cpu().numpy()  # [n_states, d]
        # Orthonormal basis for the row-space of W (the encoding subspace).
        Q = _orthonormal_basis(W)
        Qs.append(Q)
        print(f"  factor {i}: train_acc={results[i]['train_acc']:.3f} "
              f"val_acc={results[i]['val_acc']:.3f}")
    return dict(results=results, Q=Qs, d=d, ell=ell)


def _orthonormal_basis(W: np.ndarray) -> np.ndarray:
    """Orthonormal basis [d, r] for the row-space of W [r, d]."""
    # SVD: W = U S Vh -> row space = columns of U (or rows of Vh).
    U, S, Vh = np.linalg.svd(W, full_matrices=False)  # U: [r, r] (r=min)
    # Use the right singular vectors (rows of Vh) spanning the row space.
    rank = int(np.sum(S > 1e-8 * S.max()))
    basis = Vh[:rank]  # [rank, d]
    # QR to orthonormalize
    Q, _ = np.linalg.qr(basis.T)  # [d, rank]
    return Q


def save_probes(path: str | Path, probes: dict, config: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Q = {str(i): np.asarray(q) for i, q in enumerate(probes["Q"])}
    np.savez(str(path), **Q, results=json.dumps(probes["results"]).encode())
    with open(path.parent / "probe_config.json", "w") as f:
        json.dump(config, f, indent=2)


def load_probes(path: str | Path) -> dict:
    with np.load(str(path)) as z:
        keys = [k for k in z.files if k not in ("results",)]
        Q = {int(k): z[k] for k in keys}
        results = json.loads(z["results"].decode())
    return dict(Q=Q, results=results)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seqs", type=int, default=6000)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from src.models.transformer import SmallTransformer, TransformerConfig
    from src.data.hmm_generator import HMMDataset
    ckpt = torch.load(a.ckpt, map_location="cpu")
    tcfg = TransformerConfig(**ckpt["config"])
    model = SmallTransformer(tcfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    ds = HMMDataset.load(Path(a.data) / "hmm_val.npz")
    print(f"fitting latent probes at layer {a.layer} on {a.max_seqs} val seqs")
    probes = fit_latent_probes(model, ds.tokens, ds.latents, a.layer, dev,
                               max_seqs=a.max_seqs)
    save_probes(Path(a.out) / f"probes_layer{a.layer}.npz", probes,
                dict(layer=a.layer, ckpt=a.ckpt, d=probes["d"]))
    print("saved probes ->", a.out)
