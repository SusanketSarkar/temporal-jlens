"""Generate an HMM dataset for a given velocity condition and train a model.

Used for the angular-velocity sweep (Exp 5): keep factor 0 stationary
(v=0) and vary factor 1's velocity in {1, 2, 4}. The theoretical latent
oscillation frequency for factor 1 is 2*pi*v/8.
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
    a.add_argument("--velocity", type=int, required=True,
                   help="velocity of factor 1 (factor 0 stays at v=0)")
    a.add_argument("--persistence", type=float, default=0.85)
    a.add_argument("--n-seqs", type=int, default=30000)
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--seed", type=int, default=100)
    a.add_argument("--data-root", default="/data/susanket/text/jlens/datasets")
    a.add_argument("--ckpt-root", default="/data/susanket/text/jlens/checkpoints")
    a = a.parse_args()

    name = f"hmm_v{a.velocity}"
    data_dir = Path(a.data_root) / name
    cfg = HMMConfig(
        n_latents=2, n_states=8, persistence=a.persistence,
        velocity=[0, a.velocity], diffusion=0.25, reveal=0.2, seq_len=192,
        n_seqs=a.n_seqs, seed=a.seed)
    print(f"[{name}] generating dataset (v={a.velocity}, lam={a.persistence}) ...",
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
