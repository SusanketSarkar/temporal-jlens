"""Persistence sweep (Exp 4) — latent alignment of the standard J-lens vs lambda.

For each persistence condition (lambda in {0.70, 0.85, 0.95}; velocities fixed
at [0,2] so only lambda changes), we:
  1. fit linear latent-state probes to get the ground-truth latent directions Q,
  2. compute the standard J-lens J_{ell,64}(0) (zero-frequency, H=64) and its
     latent alignment A_i for each factor,
  3. compute the frequency-sweep alignment for the oscillatory factor (v=2 ->
     omega=pi/2),
  4. record spectrum concentration (effective / stable rank).
Then we plot alignment vs persistence (Figure 6).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.hmm_generator import HMMDataset
from src.models.transformer import SmallTransformer, TransformerConfig
from src.jacobian.lag_jacobian import load_lag_aggregates
from src.analysis import experiments as ex
from src.evaluation.latent_probes import fit_latent_probes

DATA_ROOT = "/data/susanket/text/jlens/datasets"
CKPT_ROOT = "/data/susanket/text/jlens/checkpoints"


def analyze(model, ds, K, ell, dev, k=8):
    probes = fit_latent_probes(model, ds.tokens, ds.latents, ell, dev,
                               epochs=40, max_seqs=1500)
    Q = [np.asarray(q) for q in probes["Q"]]
    val_acc = probes["results"]

    J0 = ex.aggregate_horizon(K, ell, 64)
    U0, S0, V0 = ex.svd(J0)
    spec0 = ex.spectrum_metrics(J0)

    # standard J-lens alignment per factor
    align_std = {i: ex.latent_alignment(V0, Q[i], k) for i in range(len(Q))}

    # frequency sweep alignment per factor
    freqs = [0.0, np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
    align_freq = {i: {} for i in range(len(Q))}
    for w in freqs:
        Vw = ex.svd(ex.aggregate_frequency(K, ell, 64, w))[2]
        for i in range(len(Q)):
            align_freq[i][round(float(w), 4)] = ex.latent_alignment(Vw, Q[i], k)

    # random baseline for the standard lens
    rand_base = ex.random_alignment_baseline(V0, Q[0], k, seed=0)
    return {
        "val_acc": val_acc,
        "standard_align": align_std,
        "freq_align": align_freq,
        "spec": {"effective_rank": spec0["effective_rank"],
                 "stable_rank": spec0["stable_rank"],
                 "top_sv": [float(x) for x in S0[:4]]},
        "random_baseline": rand_base,
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ell", type=int, default=2)
    a.add_argument("--out", default="/data/susanket/text/jlens/results/persistence")
    a = a.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # persistence -> (name, lag-agg path)
    conds = [
        (0.70, "hmm_p070", "hmm_p070_seed0", out_dir / "lag_agg_p070.npz"),
        (0.85, "hmm_base", "hmm_base_seed0",
         "/data/susanket/text/jlens/results/hmm_base/lag_agg_layer123.npz"),
        (0.95, "hmm_p095", "hmm_p095_seed0", out_dir / "lag_agg_p095.npz"),
    ]
    results = {}
    for lam, dname, cname, lagpath in conds:
        print(f"=== persistence {lam} ({cname}) ===", flush=True)
        ds = HMMDataset.load(Path(DATA_ROOT) / dname / "hmm_val.npz")
        ckpt = torch.load(Path(CKPT_ROOT) / cname / "best.pt", map_location="cpu")
        model = SmallTransformer(TransformerConfig(**ckpt["config"])).to(dev)
        model.load_state_dict(ckpt["state_dict"]); model.eval()
        K = load_lag_aggregates(str(lagpath))
        results[str(lam)] = analyze(model, ds, K, a.ell, dev)
        print(f"  std align = "
              f"{ {i: round(results[str(lam)]['standard_align'][i], 4) for i in results[str(lam)]['standard_align']} }",
              flush=True)

    with open(out_dir / "persistence_sweep.json", "w") as f:
        json.dump(_jsonify(results), f, indent=2)
    print("saved ->", out_dir / "persistence_sweep.json")

    # ---- Figure 6 -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lams = sorted(results.keys(), key=float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    # (a) standard J-lens alignment per factor
    ax = axes[0]
    for i in [0, 1]:
        ys = [results[l]["standard_align"][i] for l in lams]
        ax.plot([float(l) for l in lams], ys, marker="o",
                label=f"factor {i} (v={0 if i==0 else 2})")
    ax.set_xlabel("persistence lambda"); ax.set_ylabel("latent alignment A_i (top-8)")
    ax.set_title(f"Standard J-lens (H=64, omega=0) latent alignment vs lambda (layer {a.ell})")
    ax.legend(); ax.grid(alpha=0.3)
    # (b) frequency-alignment peak for the oscillatory factor (factor 1)
    ax = axes[1]
    for l in lams:
        fa = results[l]["freq_align"][1]
        ws = sorted(fa)
        peak_w = ws[int(np.argmax([fa[w] for w in ws]))]
        ax.annotate(f"lambda={l}\npeak w={peak_w:.2f}",
                    xy=(float(l), fa[peak_w]), ha="center", fontsize=7)
    # plot the full frequency-alignment curve for each lambda (factor 1)
    for l in lams:
        fa = results[l]["freq_align"][1]
        ax.plot(sorted(fa, key=float), [fa[w] for w in sorted(fa, key=float)],
                marker="o", lw=1, label=f"factor1 lambda={l}")
    ax.set_xlabel("filter frequency omega (rad/token)")
    ax.set_ylabel("latent alignment A_1 (top-8)")
    ax.set_title("Oscillatory-factor alignment vs omega (per lambda)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_persistence.png", dpi=120)
    print("figure ->", out_dir / "fig6_persistence.png")


def _jsonify(o):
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


if __name__ == "__main__":
    main()
