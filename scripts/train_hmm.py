"""Generate the base HMM dataset and train the base controlled transformer.

Canonical P0 pipeline for the primary experiments (Exp 0-3, H1-H4). The base
condition matches the plan's suggested starting point:

    n_latents=2, n_states=8, persistence=0.85, velocity=[0, 2],
    diffusion=0.25, reveal=0.2, seq_len=192, n_seqs=30000, seed=100.

Factor 0 is stationary (v=0); factor 1 oscillates with angular velocity v=2
(period 8/2 = 4 tokens). Both are persistent at lambda=0.85.

Usage:
    python scripts/train_hmm.py
    python scripts/train_hmm.py --config configs/transformer.yaml
    python scripts/train_hmm.py --epochs 30 --n-seqs 50000 --seed 100
    python scripts/train_hmm.py --persistence 0.9 --velocity 0 2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.hmm_generator import HMMConfig, generate_dataset, HMMDataset
from src.models.transformer import TransformerConfig
from src.training.train import train
from src.utils.config import load_yaml

# Keys a YAML config may provide, grouped by target.
HMM_KEYS = {"n_latents", "n_states", "persistence", "velocity", "diffusion",
            "reveal", "seq_len", "n_seqs", "seed"}
MODEL_KEYS = {"d_model", "n_layers", "n_heads", "d_mlp", "context_len", "rope_base",
              "tie_weights", "dropout", "vocab_size"}
TRAIN_KEYS = {"epochs", "batch_size", "lr", "weight_decay", "model_seed", "device",
              "name"}
ALL_KEYS = HMM_KEYS | MODEL_KEYS | TRAIN_KEYS


def _config_defaults(config_path: str | None) -> dict:
    if not config_path:
        return {}
    cfg = load_yaml(config_path)
    return {k: v for k, v in cfg.items() if k in ALL_KEYS}


def main():
    # Pre-parse only --config so the YAML can supply defaults for the rest.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    d = _config_defaults(pre_args.config)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=pre_args.config,
                   help="YAML config (e.g. configs/transformer.yaml) supplying defaults")
    # data
    p.add_argument("--n-latents", type=int, default=d.get("n_latents", 2))
    p.add_argument("--n-states", type=int, default=d.get("n_states", 8))
    p.add_argument("--persistence", type=float, default=d.get("persistence", 0.85))
    p.add_argument("--velocity", type=int, nargs="+", default=d.get("velocity", [0, 2]))
    p.add_argument("--diffusion", type=float, default=d.get("diffusion", 0.25))
    p.add_argument("--reveal", type=float, default=d.get("reveal", 0.2))
    p.add_argument("--seq-len", type=int, default=d.get("seq_len", 192))
    p.add_argument("--n-seqs", type=int, default=d.get("n_seqs", 30000))
    p.add_argument("--seed", type=int, default=d.get("seed", 100), help="data seed")
    # model
    p.add_argument("--d-model", type=int, default=d.get("d_model", 128))
    p.add_argument("--n-layers", type=int, default=d.get("n_layers", 4))
    p.add_argument("--n-heads", type=int, default=d.get("n_heads", 4))
    p.add_argument("--d-mlp", type=int, default=d.get("d_mlp", 512))
    p.add_argument("--dropout", type=float, default=d.get("dropout", 0.1))
    # training
    p.add_argument("--epochs", type=int, default=d.get("epochs", 20))
    p.add_argument("--batch-size", type=int, default=d.get("batch_size", 64))
    p.add_argument("--lr", type=float, default=d.get("lr", 3e-4))
    p.add_argument("--weight-decay", type=float, default=d.get("weight_decay", 0.1))
    p.add_argument("--model-seed", type=int, default=d.get("model_seed", 0))
    p.add_argument("--device", default=d.get("device", "cuda"))
    p.add_argument("--name", default=d.get("name", "hmm_base"),
                   help="dataset/checkpoint tag")
    p.add_argument("--data-root", default="/data/susanket/text/jlens/datasets")
    p.add_argument("--ckpt-root", default="/data/susanket/text/jlens/checkpoints")
    a = p.parse_args()

    assert len(a.velocity) == a.n_latents, "one velocity per latent factor"

    data_dir = Path(a.data_root) / a.name
    cfg = HMMConfig(
        n_latents=a.n_latents, n_states=a.n_states, persistence=a.persistence,
        velocity=list(a.velocity), diffusion=a.diffusion, reveal=a.reveal,
        seq_len=a.seq_len, n_seqs=a.n_seqs, seed=a.seed)

    print(f"[{a.name}] HMM config: {cfg.__dict__}", flush=True)
    print(f"[{a.name}] generating dataset -> {data_dir}", flush=True)
    generate_dataset(cfg, data_dir)

    train_ds = HMMDataset.load(data_dir / "hmm_train.npz")
    val_ds = HMMDataset.load(data_dir / "hmm_val.npz")

    tcfg = TransformerConfig(d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
                             d_mlp=a.d_mlp, vocab_size=cfg.vocab_size,
                             context_len=cfg.seq_len, dropout=a.dropout)
    ckpt_dir = Path(a.ckpt_root) / f"{a.name}_seed{a.model_seed}"
    print(f"[{a.name}] Transformer config: {tcfg.__dict__}", flush=True)
    print(f"[{a.name}] training -> {ckpt_dir}", flush=True)
    hist = train(tcfg, train_ds, val_ds, ckpt_dir, epochs=a.epochs,
                 batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
                 seed=a.model_seed, device=a.device)
    best = min(hist["history"], key=lambda r: r["val_loss"])
    print(f"[{a.name}] done. best val loss {hist['best_val_loss']:.4f} "
          f"(val_acc {best['val_acc']:.4f} @ epoch {best['epoch']}); ckpt -> {hist['ckpt']}",
          flush=True)


if __name__ == "__main__":
    main()
