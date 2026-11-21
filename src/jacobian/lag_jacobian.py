"""Compute and cache lag-specific averaged Jacobians K_{ell, tau}.

    K_{ell,tau} = E_{x,t} [ dh_{L,t+tau} / d h_{ell,t} ]     (d x d)

The full matrix is recovered by taking, for each output coordinate a, the
gradient of the scalar ``h_{L,t+tau,a}`` with respect to the source position
``h_{ell,t,:}``; that gradient is row ``a`` of ``K_{ell,tau}``. We average
these rows over sequences and source positions. All accumulation is FP32.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch


def _sample_positions(T: int, n_positions: int, max_lag: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Source positions t with t + max_lag < T."""
    hi = max(T - max_lag - 1, 1)
    if n_positions >= hi:
        return np.arange(hi)
    return np.sort(rng.choice(hi, size=n_positions, replace=False))


def compute_lag_jacobian_for_tau(model, sequences: np.ndarray, ell: int, tau: int,
                                 n_seqs: int, n_positions: int,
                                 device: torch.device,
                                 rng: np.random.Generator) -> np.ndarray:
    """Return K_{ell,tau} = E_{x,t}[ dh_{L,t+tau} / dh_{ell,t} ]  (d x d, fp32)."""
    d = model.d_model()
    n = min(n_seqs, sequences.shape[0])
    T = sequences.shape[1]
    pos = _sample_positions(T, n_positions, tau, rng)
    model.eval()

    acc = torch.zeros(d, d, dtype=torch.float32, device=device)
    count = 0
    with torch.no_grad():
        for s in range(n):
            x = torch.from_numpy(sequences[s:s + 1]).long().to(device)
            h_ell = model.forward_prefix(ell, x)  # [1, T, d]
            base = h_ell.detach()
            for t in pos:
                # Full Jacobian df/d(base[t,:]) where f(base) = h_{L,t+tau}.
                def f(h, _t=int(t)):
                    return model.forward_suffix(ell, h)[0, _t + tau, :]
                J_full = torch.func.jacrev(f)(base)  # [d, 1, T, d]
                acc += J_full[:, 0, t, :].detach()  # [d, d]
                count += 1
    return (acc / max(count, 1)).cpu().numpy()


def _cache_is_valid(meta: dict, layers: list[int], n_seqs: int,
                    n_positions: int, max_lag: int, d: int) -> bool:
    """A cached aggregate is reusable only if its generation parameters match."""
    if meta.get("layers") != list(layers):
        return False
    if meta.get("max_lag") != max_lag:
        return False
    if meta.get("n_seqs") != n_seqs or meta.get("n_positions") != n_positions:
        return False
    if meta.get("d") != d:
        return False
    return True


def compute_lag_aggregates(model, sequences: np.ndarray, layers: list[int],
                           n_seqs: int, n_positions: int, max_lag: int,
                           device: torch.device, seed: int = 0,
                           out_path: str | Path | None = None,
                           verbose: bool = True) -> dict:
    """Compute K_{ell,tau} for tau in [0, max_lag), ell in layers; optional cache.

    A cache is reused only if its generation parameters (layers, max_lag,
    n_seqs, n_positions, d) all match the current request; otherwise it is
    recomputed. This prevents a stale cache (e.g. with fewer layers) from being
    silently used and causing KeyErrors downstream.
    """
    if out_path is not None and Path(out_path).exists():
        try:
            meta = load_meta(out_path)
            if _cache_is_valid(meta, layers, n_seqs, n_positions, max_lag,
                               model.d_model()):
                print(f"reusing cached lag aggregates -> {out_path}", flush=True)
                return load_lag_aggregates(out_path)
            print("cache parameters mismatch; recomputing ...", flush=True)
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass

    rng = np.random.default_rng(seed)
    out = {}
    d = model.d_model()
    for ell in layers:
        for tau in range(max_lag):
            t0 = time.time()
            K = compute_lag_jacobian_for_tau(
                model, sequences, ell, tau, n_seqs, n_positions, device, rng)
            out[(ell, tau)] = K
            if verbose and (tau % 8 == 0 or tau == max_lag - 1):
                print(f"  ell={ell} tau={tau}  ||K||_F={np.linalg.norm(K):.4f} "
                      f"({time.time() - t0:.1f}s)", flush=True)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"{ell}_{tau}": K for (ell, tau), K in out.items()}
        np.savez(str(out_path), **payload)
        with open(out_path.parent / "lag_jacobian_meta.json", "w") as f:
            json.dump(dict(n_seqs=n_seqs, n_positions=n_positions,
                           max_lag=max_lag, layers=layers, seed=seed, d=d),
                      f, indent=2)
        print("cached ->", out_path)
    return out


def load_lag_aggregates(path: str | Path) -> dict:
    data = np.load(path)
    return {tuple(map(int, k.split("_"))): data[k] for k in data.files}


def load_meta(path: str | Path) -> dict:
    return json.load(open(Path(path).parent / "lag_jacobian_meta.json"))
