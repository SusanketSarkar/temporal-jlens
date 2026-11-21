"""Figure generation for the HMM J-lens experiments (matplotlib, Agg backend)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup(figsize=(6, 4.5), dpi=130):
    plt.rcParams.update({
        "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
        "figure.dpi": dpi, "savefig.bbox": "tight",
    })
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def save(fig, path):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def fig_horizon_spectrum(results: dict, layer: int, out: str, title: str):
    """Figure 2: singular spectrum + effective rank vs horizon H."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    hs = sorted(results.keys())
    ax = axes[0]
    for h in hs:
        sv = results[h]["singular_values"]
        ax.semilogy(range(1, len(sv) + 1), sv, marker="o", ms=3, lw=1,
                    label=f"H={h}")
    ax.set_xlabel("singular index i")
    ax.set_ylabel("sigma_i (log scale)")
    ax.set_title(f"Singular spectrum vs horizon (layer {layer})")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    ax.plot(hs, [results[h]["effective_rank"] for h in hs], marker="o")
    ax.set_xlabel("horizon H")
    ax.set_ylabel("effective rank")
    ax.set_title(f"Effective rank vs H (layer {layer})")
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, out)


def fig_subspace_heatmap(overlap: dict, out: str, title: str,
                         labels: list | None = None):
    """Figure 3: pairwise subspace overlap heatmap. overlap[(a,b)] = value."""
    keys = sorted(set([a for a, b in overlap] + [b for a, b in overlap]))
    if labels is not None:
        keys = [int(x) for x in labels]
    M = np.zeros((len(keys), len(keys)))
    for (a, b), v in overlap.items():
        ia = keys.index(int(a)); ib = keys.index(int(b))
        M[ia, ib] = v
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(keys)), [f"{k}" for k in keys])
    ax.set_yticks(range(len(keys)), [f"{k}" for k in keys])
    ax.set_xlabel("horizon H (columns)")
    ax.set_ylabel("horizon H (rows)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="mean squared projection overlap")
    save(fig, out)


def fig_frequency_alignment(align: dict, out: str, title: str,
                            freqs: list | None = None,
                            theoretical: dict | None = None):
    """Figure 4: latent alignment vs frequency, per latent factor."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    factors = sorted(set(f for (f, w) in align))
    for f in factors:
        ws = sorted(w for (ff, w) in align if ff == f)
        vals = [align[(f, w)] for w in ws]
        ax.plot(ws, vals, marker="o", label=f"latent factor {f}")
    if theoretical:
        for f, w_th in theoretical.items():
            ax.axvline(w_th, ls="--", alpha=0.5,
                       label=f"theory f{f}: {w_th:.2f} rad/tok")
    ax.set_xlabel("frequency omega (radians / token)")
    ax.set_ylabel("latent alignment  A_i(omega)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    save(fig, out)


def fig_lag_propagation(mag: dict, out: str, title: str, taus: list | None = None):
    """Figure 5: lag-resolved magnitude and directional response vs lag tau.

    ``mag`` maps a series name -> a list of values aligned to ``taus``.
    """
    if taus is None:
        first = next(iter(mag.values()))
        taus = list(range(len(first)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    for key, vals in mag.items():
        ax.plot(taus, vals, marker="o", ms=3, label=key)
    ax.set_xlabel("lag tau (tokens)")
    ax.set_ylabel("magnitude")
    ax.set_title("Lag-resolved response magnitude")
    ax.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, out)


def fig_persistence(persist: dict, out: str, title: str):
    """Figure 6: latent alignment vs persistence."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for key, vals in persist.items():
        xs = sorted(vals)
        ax.plot(xs, [vals[x] for x in xs], marker="o", label=key)
    ax.set_xlabel("persistence lambda")
    ax.set_ylabel("zero-frequency latent alignment")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save(fig, out)


def fig_velocity(vel: dict, out: str, title: str):
    """Figure 7: preferred frequency vs angular velocity."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for key, vals in vel.items():
        xs = sorted(vals)
        ax.plot(xs, [vals[x] for x in xs], marker="o", label=key)
    ax.set_xlabel("angular velocity v (states/token)")
    ax.set_ylabel("best-aligned frequency (rad/token)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save(fig, out)


def fig_intervention(results: dict, out: str, title: str):
    """Figure 8: change in correct-answer log-prob vs intervention strength."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    alphas = results.get("alphas", [])
    for key, vals in results.items():
        if key == "alphas":
            continue
        ax.plot(alphas, vals, marker="o", label=key)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("intervention strength alpha")
    ax.set_ylabel("delta log P(correct answer)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    save(fig, out)
