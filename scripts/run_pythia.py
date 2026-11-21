"""Pythia-160M generalization analysis (Exp 8, H5).

Goal: check whether the horizon- and frequency-dependent J-lens effects
observed in the controlled HMM model also appear qualitatively in a
pretrained language model on natural-language sequences. No ground-truth
latents here, so we focus on:
  - does the singular spectrum change systematically across horizons?
  - are frequency-specific right-singular subspaces measurably different?
  - do different layers show different horizon sensitivity?
This is a qualitative replication test, not a semantic identification.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.models.pretrained import PythiaModel
from src.jacobian.lag_jacobian import compute_lag_aggregates, load_lag_aggregates
from src.analysis import experiments as ex

# A diverse natural-language corpus (public-domain style) providing varied context.
CORPUS = (
    "The river ran quickly through the valley carrying sediment from the mountains "
    "upstream where the glaciers had melted during the long summer season. Farmers "
    "along its banks planted wheat and barley in the spring and harvested the crops "
    "before the autumn rains returned to the highlands. The trade routes followed the "
    "waterways connecting the coastal cities to the inland markets where merchants "
    "exchanged goods and stories with travellers from distant lands. "
    "A mathematician proved that the sum of the angles in a triangle equals two "
    "right angles by drawing a parallel line through one vertex and comparing the "
    "corresponding angles formed with the base. This result, known since the time "
    "of Euclid, underlies much of the geometry used in architecture and astronomy. "
    "The telescope improved over the centuries from a simple tube with two lenses "
    "to instruments with mirrors polished to a curvature of less than a hair width. "
    "Astronomers used them to measure the orbits of planets and to discover moons "
    "around the gas giants that had never been seen before with the naked eye. "
    "In the kitchen, the chef prepared a soup by first sauteing onions and carrots "
    "in olive oil until they turned golden and sweet. Then she added the tomatoes, "
    "a pinch of salt, and a bay leaf, and let the mixture simmer for an hour until "
    "the flavours merged into a single rich and balanced taste. "
    "The team practiced their strategy all week before the important match, "
    "reviewing the opposing players habits and preparing set plays for each phase "
    "of the game. On the day of the match the stadium was full and the crowd noise "
    "rose with every point scored, the players drawing energy from the support. "
    "History records that the bridge was built over three years by workers who "
    "quarried the stone from the nearby hillside and carried it by cart to the site "
    "where masons raised the arches stone by stone in a careful sequence. "
    "The garden bloomed in sequence, first the tulips in early spring, then the "
    "roses climbing the trellis through the summer months, and finally the asters "
    "filling the borders with purple and blue just before the first frost arrived. "
)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--layers", default="3,6")
    a.add_argument("--n-seqs", type=int, default=4)
    a.add_argument("--n-positions", type=int, default=4)
    a.add_argument("--max-lag", type=int, default=16)
    a.add_argument("--seq-len", type=int, default=64)
    a.add_argument("--horizons", default="1,2,4,8,16")
    a.add_argument("--freqs", default="0,pi/4,pi/2,3pi/4,pi")
    a.add_argument("--out", default="/data/susanket/text/jlens/results/pythia")
    a.add_argument("--corpus-file", default=None,
                   help="optional .txt with natural text (e.g. WikiText-103)")
    a = a.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("loading Pythia-160M ...", flush=True)
    p = PythiaModel(device=str(dev))
    print(f"Pythia: d={p.d} L={p.L}", flush=True)

    # corpus text: real natural text (WikiText-103) if provided, else built-in sample
    if a.corpus_file and Path(a.corpus_file).exists():
        CORPUS = Path(a.corpus_file).read_text()
        src = f"{a.corpus_file} ({len(CORPUS)} chars)"
    else:
        src = "built-in public-domain-style sample"
    print(f"corpus: {src}", flush=True)

    # Build sequences by tokenizing individual text chunks (so long corpora are not
    # truncated to the model context), keeping chunks long enough to give T tokens.
    T = min(a.seq_len, 128)
    words = CORPUS.split()
    chunk_words = max(40, T)  # ~T words per chunk
    chunks = [" ".join(words[i:i + chunk_words])
              for i in range(0, len(words), chunk_words)]
    pad = p.tok.pad_token_id or 0
    seqs = []
    for c in chunks:
        if len(seqs) >= a.n_seqs:
            break
        ids = p.tok(c, add_special_tokens=False)["input_ids"]
        ids = ids[:T]
        if len(ids) < max(8, T // 2):
            continue
        s = torch.tensor(ids, dtype=torch.long)
        if s.shape[0] < T:
            s = torch.cat([s, torch.full((T - s.shape[0],), pad, dtype=torch.long)])
        seqs.append(s)
    print(f"sequences: {len(seqs)} x {T} tokens (from {len(chunks)} chunks)",
          flush=True)

    layers = [int(x) for x in a.layers.split(",")]
    # sequences as a list of 1-D tensors (the lag-jacobian code expects a
    # numpy-like batch; adapt by passing a list).
    seq_array = np.stack([s.numpy() for s in seqs])
    lag_path = out_dir / "lag_agg.npz"
    print(f"computing lag aggregates: layers={layers} n_seqs={len(seqs)} "
          f"n_positions={a.n_positions} max_lag={a.max_lag}", flush=True)
    K = compute_lag_aggregates(p, seq_array, layers, len(seqs), a.n_positions,
                               a.max_lag, dev, seed=0, out_path=str(lag_path))

    horizons = [int(x) for x in a.horizons.split(",")]
    freqs = [parse_freq(x) for x in a.freqs.split(",")]

    results = {}
    for ell in layers:
        # horizon sweep: spectrum + subspace overlap
        spec = {H: ex.spectrum_metrics(ex.aggregate_horizon(K, ell, H))
                for H in horizons}
        overlap = {}
        for H1 in horizons:
            for H2 in horizons:
                if H2 < H1:
                    continue
                V1 = ex.svd(ex.aggregate_horizon(K, ell, H1))[2]
                V2 = ex.svd(ex.aggregate_horizon(K, ell, H2))[2]
                overlap[f"{H1}_{H2}"] = ex.subspace_overlap(V1, V2, k=8)["mean_sq_overlap"]
        # frequency sweep: subspace overlap vs zero-frequency
        J0 = ex.aggregate_frequency(K, ell, 32, 0.0, "rect")
        V0 = ex.svd(J0)[2]
        foverlap = {repr(f): ex.subspace_overlap(V0, ex.svd(
            ex.aggregate_frequency(K, ell, 32, f, "rect"))[2], k=8)["mean_sq_overlap"]
            for f in freqs}
        results[ell] = dict(spectrum=spec, horizon_overlap=overlap,
                            freq_overlap=foverlap,
                            zero_freq_equiv=ex.zero_frequency_equivalence(K, ell, 16),
                            fourier_sym=ex.fourier_conjugate_symmetry(K, ell, 16, np.pi / 4))
        print(f"layer {ell}: eff_rank by H = "
              f"{{{', '.join(str(h)+':'+str(round(spec[h]['effective_rank'],2)) for h in horizons)}}}",
              flush=True)

    with open(out_dir / "pythia_results.json", "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)
    print("saved ->", out_dir / "pythia_results.json")

    # figure: effective rank vs horizon per layer
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for ell in layers:
        xs = horizons
        spec_d = results[ell]["spectrum"]
        ys = [spec_d[h]["effective_rank"] for h in horizons]
        ax.plot(xs, ys, marker="o", label=f"layer {ell}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("horizon H (number of future-token lags)")
    ax.set_ylabel("effective rank")
    ax.set_title("Pythia-160M: effective rank of J_{ell,H} vs horizon\n"
                 "(natural-language sequences, no ground-truth latents)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig9_pythia_horizon.png", dpi=110)
    print("figure ->", out_dir / "fig9_pythia_horizon.png")


def parse_freq(s: str) -> float:
    s = s.strip()
    if s == "0":
        return 0.0
    import math
    s = s.replace("pi", str(math.pi))
    return float(eval(s))


if __name__ == "__main__":
    main()
