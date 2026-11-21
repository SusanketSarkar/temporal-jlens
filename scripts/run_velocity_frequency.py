"""Angular-velocity sweep (Exp 5): show the frequency of maximum latent
alignment tracks the latent's angular velocity.

Factor 1 (the oscillatory factor) has velocity v in {1, 4} in dedicated
models, and v=0 / v=2 in the base model (factor 0 / factor 1). Theoretical
oscillation frequency is 2*pi*v/8 radians/token. For each velocity we compute
the frequency sweep and plot alignment A_1(omega), marking the theoretical peak.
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
from src.jacobian.lag_jacobian import compute_lag_aggregates, load_lag_aggregates
from src.analysis import experiments as ex

N_SEQS, N_POS, MAX_LAG, ELL, K_DIM = 48, 16, 64, 2, 8


def _freq_sweep(Kagg, Q, H=40):
    freqs = [2 * np.pi * k / H for k in range(H + 1)]
    aligns = []
    for omega in freqs:
        Jw = ex.aggregate_frequency(Kagg, ELL, H, float(omega), "rect")
        U, S, V = ex.svd(Jw)
        aligns.append(ex.latent_alignment(V, Q, k=K_DIM))
    return freqs, aligns


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", default="/data/susanket/text/jlens/datasets")
    a.add_argument("--ckpt-root", default="/data/susanket/text/jlens/checkpoints")
    a.add_argument("--base-ckpt",
                   default="/data/susanket/text/jlens/checkpoints/hmm_base_seed0/best.pt")
    a.add_argument("--base-data", default="/data/susanket/text/jlens/datasets/hmm_base")
    a.add_argument("--base-lagagg",
                   default="/data/susanket/text/jlens/results/hmm_base/lag_agg_layer123.npz")
    a.add_argument("--out", default="/data/susanket/text/jlens/results/velocity_sweep")
    a = a.parse_args()

    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # base model: factor 0 (v=0) and factor 1 (v=2) share the base lag aggregates
    ckpt = torch.load(a.base_ckpt, map_location="cpu")
    base = SmallTransformer(TransformerConfig(**ckpt["config"])).to(dev)
    base.load_state_dict(ckpt["state_dict"]); base.eval()
    ds_base = HMMDataset.load(Path(a.base_data) / "hmm_val.npz")
    K_base = load_lag_aggregates(a.base_lagagg)
    probes = fit_latent_probes(base, ds_base.tokens, ds_base.latents, ELL, dev,
                               epochs=40, max_seqs=6000)
    Q0 = np.asarray(probes["Q"][0])
    Q1 = np.asarray(probes["Q"][1])

    results = {}
    for v, Q in [(0, Q0), (2, Q1)]:
        freqs, aligns = _freq_sweep(K_base, Q)
        results[v] = dict(freqs=freqs, aligns=aligns,
                          best_freq=float(freqs[int(np.argmax(aligns))]),
                          peak=float(max(aligns)))
        print(f"v={v}: best_freq={results[v]['best_freq']:.4f} "
              f"(theory {2*np.pi*v/8:.4f})  peak={results[v]['peak']:.4f}", flush=True)

    for v in (1, 4):
        name = f"hmm_v{v}"
        ckpt = torch.load(f"{a.ckpt_root}/{name}_seed0/best.pt", map_location="cpu")
        m = SmallTransformer(TransformerConfig(**ckpt["config"])).to(dev)
        m.load_state_dict(ckpt["state_dict"]); m.eval()
        ds = HMMDataset.load(f"{a.data_root}/{name}/hmm_val.npz")
        lag_path = f"{a.ckpt_root}/{name}_seed0/lag_agg_v{v}.npz"
        print(f"v={v}: computing/ loading lag aggregates -> {lag_path}", flush=True)
        K_v = compute_lag_aggregates(m, ds.tokens, [ELL], N_SEQS, N_POS, MAX_LAG,
                                     dev, seed=0, out_path=lag_path)
        probes = fit_latent_probes(m, ds.tokens, ds.latents, ELL, dev,
                                   epochs=40, max_seqs=6000)
        Q = np.asarray(probes["Q"][1])
        freqs, aligns = _freq_sweep(K_v, Q)
        results[v] = dict(freqs=freqs, aligns=aligns,
                          best_freq=float(freqs[int(np.argmax(aligns))]),
                          peak=float(max(aligns)))
        print(f"v={v}: best_freq={results[v]['best_freq']:.4f} "
              f"(theory {2*np.pi*v/8:.4f})  peak={results[v]['peak']:.4f}", flush=True)

    with open(out_dir / "velocity_freq.json", "w") as f:
        json.dump({str(k): v_ for k, v_ in results.items()}, f, indent=2)
    print("saved ->", out_dir / "velocity_freq.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v in sorted(results):
        r = results[v]
        ax.plot(r["freqs"], r["aligns"], marker="o", ms=3, label=f"v={v}")
        theory = 2 * np.pi * v / 8
        if theory <= max(r["freqs"]):
            ax.axvline(theory, ls=":", lw=1, alpha=0.6)
    ax.set_xlabel("frequency omega (rad/token)")
    ax.set_ylabel("latent alignment  A(omega)")
    ax.set_title("Frequency of peak alignment tracks angular velocity\n"
                 "(layer 2, k=8, dotted = theoretical 2*pi*v/8)")
    ax.legend()
    ax.set_xlim(0, np.pi)
    fig.tight_layout()
    fig.savefig(out_dir / "fig7_velocity_frequency.png", dpi=110)
    print("figure ->", out_dir / "fig7_velocity_frequency.png")


if __name__ == "__main__":
    main()
