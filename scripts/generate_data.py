"""Generate the synthetic HMM dataset (train/val/test splits) with ground-truth
latent-state arrays.

Standalone data-generation entry point (the plan's `scripts/generate_data.py`).
The base condition matches `scripts/train_hmm.py`.

Output directory contains:
    hmm_train.npz, hmm_val.npz, hmm_test.npz   # each stores: tokens, latents,
                                               # observations, config
    config.json                                # exact HMMConfig used

Usage:
    python scripts/generate_data.py
    python scripts/generate_data.py --config configs/hmm.yaml
    python scripts/generate_data.py --n-seqs 50000 --persistence 0.85 --velocity 0 2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.hmm_generator import HMMConfig, generate_dataset
from src.utils.config import load_yaml

HMM_KEYS = {"n_latents", "n_states", "persistence", "velocity", "diffusion",
            "reveal", "seq_len", "n_seqs", "seed", "name"}


def _config_defaults(config_path: str | None) -> dict:
    if not config_path:
        return {}
    cfg = load_yaml(config_path)
    return {k: v for k, v in cfg.items() if k in HMM_KEYS}


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    d = _config_defaults(pre_args.config)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=pre_args.config,
                   help="YAML config (e.g. configs/hmm.yaml) supplying defaults")
    p.add_argument("--n-latents", type=int, default=d.get("n_latents", 2))
    p.add_argument("--n-states", type=int, default=d.get("n_states", 8))
    p.add_argument("--persistence", type=float, default=d.get("persistence", 0.85))
    p.add_argument("--velocity", type=int, nargs="+", default=d.get("velocity", [0, 2]))
    p.add_argument("--diffusion", type=float, default=d.get("diffusion", 0.25))
    p.add_argument("--reveal", type=float, default=d.get("reveal", 0.2))
    p.add_argument("--seq-len", type=int, default=d.get("seq_len", 192))
    p.add_argument("--n-seqs", type=int, default=d.get("n_seqs", 30000))
    p.add_argument("--seed", type=int, default=d.get("seed", 100))
    p.add_argument("--name", default=d.get("name", "hmm_base"))
    p.add_argument("--data-root", default="/data/susanket/text/jlens/datasets")
    a = p.parse_args()

    assert len(a.velocity) == a.n_latents, "one velocity per latent factor"
    data_dir = Path(a.data_root) / a.name
    cfg = HMMConfig(
        n_latents=a.n_latents, n_states=a.n_states, persistence=a.persistence,
        velocity=list(a.velocity), diffusion=a.diffusion, reveal=a.reveal,
        seq_len=a.seq_len, n_seqs=a.n_seqs, seed=a.seed)
    print(f"[{a.name}] HMM config: {cfg.__dict__}", flush=True)
    print(f"[{a.name}] generating -> {data_dir}", flush=True)
    generate_dataset(cfg, data_dir)
    print(f"[{a.name}] done. files: {[f.name for f in sorted(data_dir.iterdir())]}",
          flush=True)


if __name__ == "__main__":
    main()
