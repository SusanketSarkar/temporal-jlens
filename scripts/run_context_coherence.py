"""H6 — Context-coherence analysis (plan Experiment 6).

Question: does global (across-context) Jacobian averaging suppress directions
that are strong within individual contexts, and do context-specific Jacobians
recover them?

Design (see src/data/context_hmm.py): context ``c`` reveals latent factor ``c``.
So a residual direction that encodes factor 0 has a *strong* downstream effect
in context 0 and a *weak* one in context 1 (and vice versa for factor 1). The
globally-averaged Jacobian mixes the two contexts; the per-context Jacobians
should recover the context-specific structure.

Measurements (per layer ell, lag tau):
  1. Subspace overlap O(A,B) between leading right-singular subspaces of:
       (J_ctx0, J_ctx1)  -> are the contexts selecting different directions?
       (J_global, J_ctx0), (J_global, J_ctx1) -> does global averaging preserve
          or dilute context-specific structure?
     Chance level for two random k-subspaces in d dims is k/d.
  2. Response dilution: for the top-k right directions v_i of J_ctx0,
       ratio_i = ||J_global v_i|| / ||J_ctx0 v_i||
     (and symmetrically for J_ctx1). Ratios well below 1 indicate that global
     averaging dilutes the context-specific response.
  3. Context coherence rho_c(v) = ||E_c[K_c v]|| / E_c[||K_c v||] for the
     leading directions (directional consistency across contexts).

All Jacobians are the lag-averaged K over (seq, position), in FP32.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.context_hmm import ContextHMMDataset  # noqa: E402
from src.models.transformer import SmallTransformer  # noqa: E402
from src.jacobian.lag_jacobian import compute_lag_jacobian_for_tau  # noqa: E402


def _subspace_overlap(V1: np.ndarray, V2: np.ndarray) -> float:
    """Normalized Frobenius overlap O = (1/k)||V1^T V2||_F^2 in [0,1]."""
    k = min(V1.shape[1], V2.shape[1])
    G = V1[:, :k].T @ V2[:, :k]
    return float((G * G).sum() / k)


def _svd_topk(J: np.ndarray, k: int):
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    V = Vt.T  # right singular vectors, [d, d]
    return S, V, U


def _jsonify(o):
    """Recursively make a nested structure JSON-serializable."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            key = "_".join(map(str, k)) if isinstance(k, tuple) else k
            if not isinstance(key, (str, int, float, bool, type(None))):
                key = str(key)
            out[key] = _jsonify(v)
        return out
    if isinstance(o, (list, tuple)):
        return [_jsonify(x) for x in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/susanket/text/jlens/checkpoints/ctxhmm/best.pt")
    ap.add_argument("--data", default="/data/susanket/text/jlens/datasets/ctxhmm_full")
    ap.add_argument("--layers", default="1,2,3")
    ap.add_argument("--tau", type=int, default=0)
    ap.add_argument("--n-seqs-per-ctx", type=int, default=40)
    ap.add_argument("--n-positions", type=int, default=24)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/data/susanket/text/jlens/results/context_coherence")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    layers = [int(x) for x in a.layers.split(",")]

    # ---- load model --------------------------------------------------------
    from src.models.transformer import TransformerConfig
    ckpt = torch.load(a.model, map_location="cpu", weights_only=False)
    model = SmallTransformer(TransformerConfig(**ckpt["config"])).to(device)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    d = model.d_model()
    print(f"model loaded: d={d}, missing={len(missing)} unexpected={len(unexpected)}")

    # ---- load test sequences ------------------------------------------------
    test = ContextHMMDataset.load(Path(a.data) / "ctxhmm_test.npz")
    ctx0_idx = test.indices_for_context(0)
    ctx1_idx = test.indices_for_context(1)
    all_idx = np.arange(test.n_seqs)
    print(f"test: n_seqs={test.n_seqs} ctx0={len(ctx0_idx)} ctx1={len(ctx1_idx)}")

    n_ctx = min(a.n_seqs_per_ctx, len(ctx0_idx), len(ctx1_idx))
    rng = np.random.default_rng(a.seed)
    ctx0_idx = ctx0_idx[rng.permutation(len(ctx0_idx))[:n_ctx]]
    ctx1_idx = ctx1_idx[rng.permutation(len(ctx1_idx))[:n_ctx]]
    # Global = a comparable sample: n_ctx from each context (both contexts).
    all_idx = np.concatenate([ctx0_idx, ctx1_idx])

    seqs_all = test.tokens[all_idx]
    seqs_ctx0 = test.tokens[ctx0_idx]
    seqs_ctx1 = test.tokens[ctx1_idx]

    chance = a.k / d
    results = {"d": d, "k": a.k, "chance_overlap": chance,
               "n_seqs_per_ctx": n_ctx, "n_positions": a.n_positions,
               "tau": a.tau, "layers": layers, "per_layer": {}}

    for ell in layers:
        t0 = time.time()
        Jg = compute_lag_jacobian_for_tau(model, seqs_all, ell, a.tau,
                                          n_seqs=len(all_idx),
                                          n_positions=a.n_positions,
                                          device=device, rng=np.random.default_rng(a.seed))
        J0 = compute_lag_jacobian_for_tau(model, seqs_ctx0, ell, a.tau,
                                          n_seqs=len(ctx0_idx),
                                          n_positions=a.n_positions,
                                          device=device, rng=np.random.default_rng(a.seed))
        J1 = compute_lag_jacobian_for_tau(model, seqs_ctx1, ell, a.tau,
                                          n_seqs=len(ctx1_idx),
                                          n_positions=a.n_positions,
                                          device=device, rng=np.random.default_rng(a.seed))

        Sg, Vg, Ug = _svd_topk(Jg, a.k)
        S0, V0, U0 = _svd_topk(J0, a.k)
        S1, V1, U1 = _svd_topk(J1, a.k)

        O_01 = _subspace_overlap(V0, V1)
        O_g0 = _subspace_overlap(Vg, V0)
        O_g1 = _subspace_overlap(Vg, V1)

        # response dilution: top-k ctx0 directions evaluated in global vs ctx0
        V0k = V0[:, :a.k]
        dilute_0 = np.array([np.linalg.norm(Jg @ v) / (np.linalg.norm(J0 @ v) + 1e-12)
                             for v in V0k.T])
        V1k = V1[:, :a.k]
        dilute_1 = np.array([np.linalg.norm(Jg @ v) / (np.linalg.norm(J1 @ v) + 1e-12)
                             for v in V1k.T])

        # context coherence rho_c(v) for the leading ctx directions
        def rho_c(v):
            r0 = np.linalg.norm(J0 @ v)
            r1 = np.linalg.norm(J1 @ v)
            mean_vec = np.linalg.norm((J0 @ v + J1 @ v) / 2)
            mean_mag = (r0 + r1) / 2
            return mean_vec / (mean_mag + 1e-12)
        rho0 = np.array([rho_c(v) for v in V0k.T])
        rho1 = np.array([rho_c(v) for v in V1k.T])

        rec = dict(
            frob=dict(all_ctx=np.linalg.norm(Jg), ctx0=np.linalg.norm(J0),
                      ctx1=np.linalg.norm(J1)),
            sv_topk_global=Sg[:a.k].tolist(),
            sv_topk_ctx0=S0[:a.k].tolist(),
            sv_topk_ctx1=S1[:a.k].tolist(),
            eff_rank_global=float(np.exp(-np.sum(np.log(Sg + 1e-30) * (Sg / Sg.sum())))),
            subspace_overlap=dict(ctx0_ctx1=O_01, global_ctx0=O_g0,
                                  global_ctx1=O_g1, chance=chance),
            dilution=dict(ctx0_in_global=dilute_0.tolist(),
                          ctx1_in_global=dilute_1.tolist()),
            rho_c=dict(ctx0_lead=rho0.tolist(), ctx1_lead=rho1.tolist()),
            seconds=time.time() - t0,
        )
        results["per_layer"][str(ell)] = rec
        print(f"ell={ell}  O(ctx0,ctx1)={O_01:.3f}  O(g,c0)={O_g0:.3f}  "
              f"O(g,c1)={O_g1:.3f}  (chance={chance:.3f})  "
              f"dilute_c0={np.mean(dilute_0):.2f} dilute_c1={np.mean(dilute_1):.2f}  "
              f"({rec['seconds']:.0f}s)", flush=True)

    with open(out_dir / "context_coherence.json", "w") as f:
        json.dump(_jsonify(results), f, indent=2)
    print("saved ->", out_dir / "context_coherence.json")

    # ---- interpretation ----------------------------------------------------
    print("\n=== Interpretation (H6) ===")
    for ell, rec in results["per_layer"].items():
        O01 = rec["subspace_overlap"]["ctx0_ctx1"]
        Og0 = rec["subspace_overlap"]["global_ctx0"]
        Og1 = rec["subspace_overlap"]["global_ctx1"]
        dc0 = np.mean(rec["dilution"]["ctx0_in_global"])
        dc1 = np.mean(rec["dilution"]["ctx1_in_global"])
        print(f"ell={ell}:")
        print(f"  ctx0 vs ctx1 overlap = {O01:.3f} (chance {chance:.3f})")
        print(f"  global vs ctx0 = {Og0:.3f}, global vs ctx1 = {Og1:.3f}")
        print(f"  mean dilution: ctx0 dirs in global = {dc0:.2f}x, "
              f"ctx1 dirs in global = {dc1:.2f}x (1.0 = no dilution)")


if __name__ == "__main__":
    main()
