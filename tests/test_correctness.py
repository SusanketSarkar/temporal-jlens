"""Mandatory correctness tests for the lag-Jacobian and lens machinery.

Covers the six required checks from plan section 9.3:
    1. Shape validation
    2. Causal masking  (dh_{L,t'}/dh_{ell,t} = 0 for t' < t)
    3. Finite differences  (Jv ~= (f(h+eps v)-f(h-eps v))/2eps)
    4. Frequency zero  (J(omega=0) == zero-frequency horizon lens)
    5. Fourier consistency  (J(-omega) == conj(J(omega)))
    6. Reproducibility  (same seed + inputs -> identical matrix)

Tests 1, 2, 3, 6 run against the real trained small transformer on the HMM
val split. Tests 4 and 5 use synthetic per-lag matrices (no model needed) to
test the aggregation formulas in isolation.
"""
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, ".")
from src.data.hmm_generator import HMMDataset
from src.models.transformer import SmallTransformer, TransformerConfig
from src.jacobian.lag_jacobian import compute_lag_jacobian_for_tau
from src.analysis import experiments as ex

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA = "/data/susanket/text/jlens/datasets/hmm_base/hmm_val.npz"
CKPT = "/data/susanket/text/jlens/checkpoints/hmm_base_seed0/best.pt"


@pytest.fixture(scope="session")
def model_ds():
    ds = HMMDataset.load(DATA)
    cfg = ds.config
    tcfg = TransformerConfig(d_model=128, n_layers=4, n_heads=4, d_mlp=512,
                             vocab_size=cfg.vocab_size, context_len=cfg.seq_len)
    m = SmallTransformer(tcfg)
    ckpt = torch.load(CKPT, map_location="cpu")
    m.load_state_dict(ckpt["state_dict"])
    m.to(DEV).eval()
    return m, ds


# ---- 1. shape validation ---------------------------------------------------
def test_shape_validation(model_ds):
    m, ds = model_ds
    K = compute_lag_jacobian_for_tau(m, ds.tokens[:4], 2, 0, 4, 4, DEV,
                                     np.random.default_rng(0))
    d = m.d_model()
    assert K.shape == (d, d), f"expected [{d},{d}], got {K.shape}"
    assert np.isfinite(K).all(), "Jacobian contains non-finite values"


# ---- 2. causal masking -----------------------------------------------------
def test_causal_masking(model_ds):
    """Perturbing h_{ell,t} must not change h_{L,t'} for t' < t.

    Uses directional finite differences (memory-efficient): for several random
    directions v, the derivative of h_{L,t'} along the perturbation at position
    t must be ~0 for every t' < t.
    """
    m, ds = model_ds
    ell, t = 2, 8
    x = torch.from_numpy(ds.tokens[0:1]).long().to(DEV)
    base = m.forward_prefix(ell, x).detach()
    d = m.d_model()
    rng = np.random.default_rng(0)
    max_ratio = 0.0
    for trial in range(10):
        v = rng.normal(size=d)
        v /= np.linalg.norm(v)
        e = torch.zeros(1, x.shape[1], d, device=DEV)
        e[0, t, :] = torch.tensor(v, device=DEV)
        eps = 1e-3
        h_p = m.forward_suffix(ell, base + eps * e).detach()[0]
        h_m = m.forward_suffix(ell, base - eps * e).detach()[0]
        dh = ((h_p - h_m) / (2 * eps)).cpu().numpy()  # [T, d]
        ref = np.linalg.norm(dh[t])  # change at the source position itself
        for tp in range(t):
            ratio = np.linalg.norm(dh[tp]) / (ref + 1e-6)
            max_ratio = max(max_ratio, ratio)
    assert max_ratio < 1e-3, f"causal violation: max past/current ratio = {max_ratio:.2e}"


# ---- 3. finite differences -------------------------------------------------
def test_finite_differences(model_ds):
    m, ds = model_ds
    ell, tau, t = 2, 1, 5
    x = torch.from_numpy(ds.tokens[0:1]).long().to(DEV)
    base = m.forward_prefix(ell, x).detach()
    d = m.d_model()

    def f(h):
        return m.forward_suffix(ell, h)[0, t + tau, :]

    J = torch.func.jacrev(f)(base)[:, 0, t, :].detach().cpu().numpy()
    v = np.random.default_rng(0).normal(size=d)
    v /= np.linalg.norm(v)
    vt = torch.tensor(v, device=DEV)
    for eps in (1e-3, 3e-3):
        e = torch.zeros(1, x.shape[1], d, device=DEV)
        e[0, t, :] = vt
        fd = (f(base + eps * e) - f(base - eps * e)).detach().cpu().numpy() / (2 * eps)
        rel = np.linalg.norm(J @ v - fd) / (np.linalg.norm(fd) + 1e-8)
        assert rel < 5e-2, f"FD mismatch rel={rel:.2e} (eps={eps})"


# ---- 4. frequency zero =====================================================
def test_frequency_zero():
    """aggregate_frequency(omega=0) must equal the zero-frequency horizon lens."""
    d = 8
    ell = 1
    K = {(ell, tau): (np.arange(d * d, dtype=np.float64).reshape(d, d) + tau)
         for tau in range(6)}
    H = 6
    J0 = ex.aggregate_frequency(K, ell, H, omega=0.0)
    Jh = ex.aggregate_horizon(K, ell, H)
    assert np.allclose(J0.real, Jh, atol=1e-10)


# ---- 5. Fourier consistency ------------------------------------------------
def test_fourier_consistency():
    """For real per-lag matrices, J(-omega) == conj(J(omega))."""
    d = 8
    ell = 1
    K = {(ell, tau): np.random.default_rng(tau).normal(size=(d, d))
         for tau in range(6)}
    H = 6
    for w in (0.3, 1.0, 2.0):
        Jp = ex.aggregate_frequency(K, ell, H, omega=w)
        Jm = ex.aggregate_frequency(K, ell, H, omega=-w)
        assert np.allclose(Jm, np.conj(Jp), atol=1e-10), f"Fourier symmetry failed at w={w}"


# ---- 6. reproducibility ----------------------------------------------------
def test_reproducibility(model_ds):
    m, ds = model_ds
    K1 = compute_lag_jacobian_for_tau(m, ds.tokens[:4], 2, 2, 4, 4, DEV,
                                      np.random.default_rng(123))
    K2 = compute_lag_jacobian_for_tau(m, ds.tokens[:4], 2, 2, 4, 4, DEV,
                                      np.random.default_rng(123))
    assert np.allclose(K1, K2, atol=1e-6), "same seed+inputs gave different Jacobians"
