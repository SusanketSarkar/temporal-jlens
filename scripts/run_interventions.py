"""Exp 7: Causal interventions on the HMM model.

Intervene on the intermediate residual h_{ell,t} along selected directions
(J-lens right singular vectors, ground-truth latent probe directions, random
directions) and measure the downstream causal effect on next-token log-prob
and on latent-state probe predictions.

This establishes whether the directions identified by the frequency-/
horizon-selective lenses have a *causal* effect on downstream behaviour
(hypothesis H4), and whether the effect is *specific* to the intended
latent factor.

Outputs: interventions.json + a dose-response figure.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.models.transformer import SmallTransformer, TransformerConfig
from src.data.hmm_generator import HMMDataset
from src.evaluation.latent_probes import fit_latent_probes
from src.jacobian.lag_jacobian import load_lag_aggregates
from src.analysis import experiments as ex


def _jsonify(o):
    if isinstance(o, dict):
        return {str(k): _jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonify(x) for x in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    return o


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--lag-agg", required=True)
    a.add_argument("--out", default="results/hmm_base")
    a.add_argument("--layer", type=int, default=2)
    a.add_argument("--n-samples", type=int, default=48)
    a.add_argument("--alphas", default="-2,-1,-0.5,0.5,1,2")
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    ell = a.layer
    alphas = [float(x) for x in a.alphas.split(",")]

    ckpt = torch.load(a.ckpt, map_location="cpu")
    model = SmallTransformer(TransformerConfig(**ckpt["config"])).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    ds = HMMDataset.load(Path(a.data) / "hmm_val.npz")
    K = load_lag_aggregates(a.lag_agg)
    d = model.d_model()

    # Fit latent probes (ground-truth latent readout directions)
    probes = fit_latent_probes(model, ds.tokens, ds.latents, ell, dev,
                               epochs=40, max_seqs=6000)
    Q = [np.asarray(q) for q in probes["Q"]]
    for i in range(len(Q)):
        print(f"factor {i}: probe val_acc={probes['results'][i]['val_acc']:.3f}",
              flush=True)
    P0_t = torch.tensor(Q[0], device=dev)  # [d, r0]
    P1_t = torch.tensor(Q[1], device=dev)  # [d, r1]

    # Directions to intervene with (all normalised)
    J_full = ex.aggregate_horizon(K, ell, 64)
    _, _, Vf = ex.svd(J_full)
    rng = np.random.default_rng(a.seed)
    directions = {
        "Jlens_leading": Vf[:, 0],
        "GT_factor0": Q[0][:, 0],
        "GT_factor1": Q[1][:, 0],
        "random_1": rng.normal(size=d),
        "random_2": rng.normal(size=d),
        "random_3": rng.normal(size=d),
    }
    for k in directions:
        directions[k] = directions[k] / np.linalg.norm(directions[k])

    eval_seqs = [torch.tensor(row, dtype=torch.long) for row in ds.tokens[:a.n_samples]]

    def evaluate(v, alpha):
        """Intervene h_{ell,t} += alpha*v at a random source position t;
        measure change in next-token log-prob and probe predictions."""
        v_t = torch.tensor(v, device=dev)
        e_ntp, e_p0, e_p1 = [], [], []
        with torch.no_grad():
            for seq in eval_seqs:
                seq = seq.unsqueeze(0).to(dev)  # [1, T]
                T = seq.shape[1]
                if T < 6:
                    continue
                t = torch.randint(2, T - 2, (1,)).item()
                correct_tok = seq[0, t + 1].item()
                # baseline
                logits_base, h_L_base = model(seq)
                lp_base = logits_base[0, t, correct_tok].item()
                p0_base = h_L_base[0, t, :] @ P0_t  # [r0]
                p1_base = h_L_base[0, t, :] @ P1_t  # [r1]
                # intervene
                h_ell = model.forward_prefix(ell, seq).clone()
                h_ell[0, t, :] = h_ell[0, t, :] + alpha * v_t
                h_L_int = model.forward_suffix(ell, h_ell)
                logits_int = model.unembed(h_L_int)
                lp_int = logits_int[0, t, correct_tok].item()
                p0_int = h_L_int[0, t, :] @ P0_t
                p1_int = h_L_int[0, t, :] @ P1_t
                e_ntp.append(lp_int - lp_base)
                e_p0.append(float((p0_int - p0_base).norm()))
                e_p1.append(float((p1_int - p1_base).norm()))
        return {
            "mean_ntp_change": float(np.mean(e_ntp)),
            "mean_probe0_change": float(np.mean(e_p0)),
            "mean_probe1_change": float(np.mean(e_p1)),
            "n": len(e_ntp),
        }

    results = {}
    for name, v in directions.items():
        curve = {repr(alpha): evaluate(v, alpha) for alpha in alphas}
        results[name] = curve
        r1 = curve[repr(1.0)]
        print(f"  {name:14s} alpha=1: dNTP={r1['mean_ntp_change']:+.4f} "
              f"| dProbe0={r1['mean_probe0_change']:.4f} "
              f"| dProbe1={r1['mean_probe1_change']:.4f}", flush=True)

    # first-order check: J_full @ v predicts the effect direction; report its
    # magnitude per direction (larger => stronger linear prediction)
    results["_Jv_norms"] = {k: float(np.linalg.norm(J_full @ v))
                            for k, v in directions.items()}
    with open(out_dir / "interventions.json", "w") as f:
        json.dump(_jsonify(results), f, indent=2)
    print("interventions ->", out_dir / "interventions.json")

    # simple dose-response figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for name, curve in results.items():
        if name.startswith("_"):
            continue
        xs = [float(x) for x in curve.keys()]
        ys = [curve[x]["mean_ntp_change"] for x in curve.keys()]
        axes[0].plot(xs, ys, marker="o", ms=3, label=name)
        ys1 = [curve[x]["mean_probe1_change"] for x in curve.keys()]
        axes[1].plot(xs, ys1, marker="o", ms=3, label=name)
    axes[0].set_xlabel("intervention alpha")
    axes[0].set_ylabel("delta next-token log-prob")
    axes[0].set_title(f"Causal effect on NTP (layer {ell})")
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("intervention alpha")
    axes[1].set_ylabel("delta factor-1 probe logit")
    axes[1].set_title(f"Effect on oscillatory latent (layer {ell})")
    axes[1].legend(fontsize=7)
    fig.suptitle("Causal intervention: direction class vs downstream effect")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "fig8_interventions.png", dpi=110)
    print("figure ->", out_dir / "figures" / "fig8_interventions.png")


if __name__ == "__main__":
    main()
