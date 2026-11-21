"""Generate an HMM dataset for a given persistence condition and train a model.

Used for the persistence sweep (Exp 4): keep the velocities fixed at
factor 0 = 0 (stationary) and factor 1 = 2 (matching the base model, so the
only thing that changes across persistence conditions is lambda), and vary the
persistence lambda in {0.70, 0.85, 0.95}. The base model (hmm_base) already
covers lambda=0.85, so this trains lambda=0.70 and lambda=0.95.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.hmm_generator import HMMConfig, generate_dataset
from src.models.transformer import TransformerConfig
from src.training.train import train
from src.data.hmm_generator import HMMDataset


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--persistence", type=float, required=True,
                   help="persistence lambda (velocity fixed at [0, 2])")
    a.add_argument("--v1", type=int, default=2,
                   help="velocity of factor 1 (factor 0 stays at v=0)")
    a.add_argument("--n-seqs", type=int, default=30000)
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--seed", type=int, default=100)
    a.add_argument("--data-root", default="/data/susanket/text/jlens/datasets")
    a.add_argument("--ckpt-root", default="/data/susanket/text/jlens/checkpoints")
    a = a.parse_args()

    tag = f"p{a.persistence:.2f}".replace(".", "")
    name = f"hmm_{tag}"
    data_dir = Path(a.data_root) / name
    cfg = HMMConfig(
        n_latents=2, n_states=8, persistence=a.persistence,
        velocity=[0, a.v1], diffusion=0.25, reveal=0.2, seq_len=192,
        n_seqs=a.n_seqs, seed=a.seed)
    print(f"[{name}] generating dataset (lambda={a.persistence}, v=[0,{a.v1}]) ...",
          flush=True)
    generate_dataset(cfg, data_dir)
    train_ds = HMMDataset.load(data_dir / "hmm_train.npz")
    val_ds = HMMDataset.load(data_dir / "hmm_val.npz")
    tcfg = TransformerConfig(d_model=128, n_layers=4, n_heads=4, d_mlp=512,
                             vocab_size=cfg.vocab_size, context_len=cfg.seq_len,
                             dropout=0.1)
    ckpt_dir = Path(a.ckpt_root) / f"{name}_seed0"
    print(f"[{name}] training ...", flush=True)
    train(tcfg, train_ds, val_ds, ckpt_dir, epochs=a.epochs, batch_size=64,
          lr=3e-4, seed=0, device="cuda")
    print(f"[{name}] done. ckpt -> {ckpt_dir}/best.pt", flush=True)


if __name__ == "__main__":
    main()
