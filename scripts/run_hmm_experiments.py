"""Run Experiments 0-5 on the HMM model from cached lag aggregates.

Usage:
  python scripts/run_hmm_experiments.py \
      --ckpt .../best.pt --data .../hmm_base \
      --lag-agg .../lag_agg_layer123.npz \
      --out /data/.../results/hmm_base

Produces metrics (JSON) and figures for:
  Exp 0  standard J-lens vs logit lens + correctness checks
  Exp 1  horizon sweep (spectrum, subspace overlap, latent alignment)
  Exp 2  lag-resolved propagation (magnitude, directional response)
  Exp 3  frequency sweep (omega-J-lens, latent alignment, controls)
  Exp 5  velocity/frequency preference (factor with v=2 peaks at pi/2)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from src.data.hmm_generator import HMMDataset
from src.models.transformer import SmallTransformer, TransformerConfig
from src.analysis import experiments as ex
from src.evaluation.latent_probes import fit_latent_probes
from src import visualization as viz
from src.visualization import plots as P


def fit_probes_for_layer(model, ds, ell, dev, max_seqs=6000):
    return fit_latent_probes(model, ds.tokens, ds.latents, ell, dev,
                             epochs=40, max_seqs=max_seqs)


def run_layer(model, ds, K, ell, dev, out_dir, vel_factors=None):
    """Run Exp 0-3,5 for one layer. Returns a dict of results."""
    res = {"layer": ell}
    probes = fit_probes_for_layer(model, ds, ell, dev)
    Q = [np.asarray(q) for q in probes["Q"]]
    res["probe_val_acc"] = probes["results"]
    d = K[(ell, 0)].shape[0]

    # ---- Correctness tests (plan section 9.3) -------------------------------
    res["tests"] = {
        "zero_freq_equivalence_relerr": ex.zero_frequency_equivalence(K, ell, 64),
        "fourier_conjugate_symmetry_relerr":
            ex.fourier_conjugate_symmetry(K, ell, 64, np.pi / 4),
    }

    # ---- Exp 0: standard J-lens (H=64, omega=0) -----------------------------
    J0 = ex.aggregate_horizon(K, ell, 64)
    U0, S0, V0 = ex.svd(J0)
    res["exp0"] = {
        "spectrum": ex.spectrum_metrics(J0),
        "top_right_sv": [V0[:, i].tolist() for i in range(4)],
    }
    # logit lens vs J-lens readout for the leading direction v:
    #   logit lens: WU @ v        (unembed the intermediate direction directly)
    #   J-lens:     WU @ (K v)    (transport v through the full Jacobian first)
    WU = (model.lm_head.weight.detach() * model.final_norm.weight.detach()).cpu().numpy()
    v_lead = V0[:, 0]
    readout_ll = WU @ v_lead
    readout_j = WU @ (J0 @ v_lead)
    res["exp0"]["jlogit_top_dir"] = {
        "Jlens_top5_tokens": np.argsort(readout_j)[-5:].tolist(),
        "Jlens_top5_weights": readout_j[np.argsort(readout_j)[-5:]].tolist(),
        "Jlens_readout_norm": float(np.linalg.norm(readout_j)),
        "LogitLens_top5_tokens": np.argsort(readout_ll)[-5:].tolist(),
        "LogitLens_readout_norm": float(np.linalg.norm(readout_ll)),
    }

    # ---- Exp 1: horizon sweep -----------------------------------------------
    horizons = [1, 2, 4, 8, 16, 32, 64]
    k = 8
    spec = {}
    V_by_H = {}
    align_by_H = {i: {} for i in range(len(Q))}
    overlap = {}
    for H in horizons:
        JH = ex.aggregate_horizon(K, ell, H)
        Uh, Sh, Vh = ex.svd(JH)
        spec[H] = ex.spectrum_metrics(JH)
        V_by_H[H] = Vh
        for i, Qi in enumerate(Q):
            align_by_H[i][H] = ex.latent_alignment(Vh, Qi, k)
    for i in range(len(Q)):
        res[f"exp1_align_factor{i}"] = align_by_H[i]
    # subspace overlap between all horizon pairs
    for a in horizons:
        for b in horizons:
            if a <= b:
                ov = ex.subspace_overlap(V_by_H[a], V_by_H[b], k)
                overlap[(a, b)] = ov["mean_sq_overlap"]
    res["exp1_overlap"] = overlap
    # random baseline for alignment (layer 0)
    res["exp1_random_baseline"] = ex.random_alignment_baseline(
        V_by_H[64], Q[0], k, seed=0)

    # ---- Exp 2: lag-resolved propagation ------------------------------------
    n_avail = max(t for (e, t) in K if e == ell) + 1
    taus = list(range(min(32, n_avail)))
    mag_fro = {t: float(np.linalg.norm(K[(ell, t)], "fro")) for t in taus}
    mag_spec = {t: float(np.linalg.norm(K[(ell, t)], 2)) for t in taus}
    # directional response for each latent factor's leading direction
    dir_resp = {}
    for i, Qi in enumerate(Q):
        q = Qi[:, 0]
        dir_resp[f"factor{i}"] = {t: ex.directional_response(K[(ell, t)], q)
                                  for t in taus}
        s = np.array([dir_resp[f"factor{i}"][t] for t in taus])
        dir_resp[f"factor{i}_autocorr"] = ex.lag_autocorrelation(s).tolist()
    res["exp2"] = {"fro": mag_fro, "spectral": mag_spec,
                   "directional": dir_resp, "taus": taus}

    # ---- Exp 3: frequency sweep (omega-J-lens) ------------------------------
    freqs = [0.0, np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
    # theoretical latent oscillation frequency: omega_i = 2*pi*v_i / n_states
    # (factor 0: v=0 -> 0 ; factor 1: v=2, n=8 -> 2*pi*2/8 = pi/2)
    n_states = 8
    velocities = [0, 2]  # base-condition HMM latent velocities (v0=0, v1=2)
    theoretical = {i: (2 * np.pi * v / n_states) % (2 * np.pi)
                   for i, v in enumerate(velocities)}
    align_by_w = {i: {} for i in range(len(Q))}
    spec_by_w = {}
    for w in freqs:
        Jw = ex.aggregate_frequency(K, ell, 64, w)
        Uw, Sw, Vw = ex.svd(Jw)
        spec_by_w[round(float(w), 4)] = ex.spectrum_metrics(Jw)
        for i, Qi in enumerate(Q):
            align_by_w[i][round(float(w), 4)] = ex.latent_alignment(Vw, Qi, k)
    for i in range(len(Q)):
        res[f"exp3_align_factor{i}"] = align_by_w[i]
    res["exp3_theoretical"] = {i: float(v) for i, v in theoretical.items()}
    res["exp3_freqs"] = [float(w) for w in freqs]
    # random-frequency control: alignment of a fixed random frequency set
    res["exp3_random_freq_control"] = _random_freq_control(K, ell, Q, k, seed=1)

    # ---- Exp 5: velocity / frequency preference -----------------------------
    # For each factor, the frequency of maximum alignment.
    best_w = {}
    for i in range(len(Q)):
        ws = sorted(align_by_w[i])
        best_w[i] = ws[int(np.argmax([align_by_w[i][w] for w in ws]))]
    res["exp5_best_freq_per_factor"] = {i: float(best_w[i]) for i in best_w}

    # ---- Figures -------------------------------------------------------------
    figs = {}
    P.fig_horizon_spectrum(spec, ell, str(out_dir / "figures" / f"fig2_horizon_spec_L{ell}.png"),
                           title=f"HMM base (seed0) layer {ell}: horizon sweep")
    P.fig_subspace_heatmap(overlap, str(out_dir / "figures" / f"fig3_subspace_L{ell}.png"),
                           title=f"Subspace overlap across horizons (layer {ell})")
    align_plot = {(i, w): align_by_w[i][w] for i in range(len(Q)) for w in align_by_w[i]}
    P.fig_frequency_alignment(
        align_plot, str(out_dir / "figures" / f"fig4_freq_align_L{ell}.png"),
        title=f"Frequency vs latent alignment (layer {ell})",
        theoretical=theoretical)
    mag_plot = {f"frobenius": [mag_fro[t] for t in taus],
                f"spectral": [mag_spec[t] for t in taus]}
    for i in range(len(Q)):
        mag_plot[f"factor{i}"] = [dir_resp[f"factor{i}"][t] for t in taus]
    P.fig_lag_propagation(mag_plot, str(out_dir / "figures" / f"fig5_lag_L{ell}.png"),
                          title=f"Lag-resolved propagation (layer {ell})", taus=taus)
    return res


def _random_freq_control(K, ell, Q, k, seed=0):
    """Negative control: alignment using a random fixed frequency assignment."""
    rng = np.random.default_rng(seed)
    vals = []
    for i, Qi in enumerate(Q):
        w_rand = float(rng.uniform(0, np.pi))
        Jw = ex.aggregate_frequency(K, ell, 64, w_rand)
        _, _, Vw = ex.svd(Jw)
        vals.append(ex.latent_alignment(Vw, Qi, k))
    return {"random_omegas": None, "alignments": vals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--lag-agg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="2")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = HMMDataset.load(Path(a.data) / "hmm_val.npz")
    cfg = ds.config
    ckpt = torch.load(a.ckpt, map_location="cpu")
    model = SmallTransformer(TransformerConfig(**ckpt["config"])).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    from src.jacobian.lag_jacobian import load_lag_aggregates
    K = load_lag_aggregates(a.lag_agg)

    all_res = {}
    for ell in [int(x) for x in a.layers.split(",")]:
        print(f"=== layer {ell} ===", flush=True)
        all_res[ell] = run_layer(model, ds, K, ell, dev, out_dir)
    with open(out_dir / "results.json", "w") as f:
        json.dump(_jsonify(all_res), f, indent=2)
    print("results ->", out_dir / "results.json")


def _jsonify(o):
    """Recursively make a nested structure JSON-serializable (tuple keys -> 'a_b')."""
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
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    return o


if __name__ == "__main__":
    main()
