"""Compute and cache lag-specific Jacobian aggregates for a trained HMM model."""
import argparse
import sys
import torch

sys.path.insert(0, ".")
from pathlib import Path
from src.data.hmm_generator import HMMDataset
from src.models.transformer import SmallTransformer, TransformerConfig
from src.jacobian.lag_jacobian import compute_lag_aggregates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--layers", default="1,2,3")
    ap.add_argument("--n-seqs", type=int, default=24)
    ap.add_argument("--n-positions", type=int, default=10)
    ap.add_argument("--max-lag", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = HMMDataset.load(Path(a.data) / "hmm_val.npz")
    cfg = ds.config
    ckpt = torch.load(a.ckpt, map_location="cpu")
    tcfg = TransformerConfig(**ckpt["config"])
    model = SmallTransformer(tcfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    layers = [int(x) for x in a.layers.split(",")]
    print(f"computing lag aggregates: layers={layers} n_seqs={a.n_seqs} "
          f"n_positions={a.n_positions} max_lag={a.max_lag}", flush=True)
    compute_lag_aggregates(
        model, ds.tokens, layers, a.n_seqs, a.n_positions, a.max_lag, dev,
        seed=a.seed, out_path=a.out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
