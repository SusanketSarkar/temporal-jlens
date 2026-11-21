"""Train the small transformer on the context-key HMM (H6) and report task
performance against theoretical references.

References (eps=0.2 reveal, n_states=8, 2 contexts):
  - uniform/marginal baseline : -[0.8 ln 0.8 + 8*0.025 ln 0.025] = 0.916 nats/tok
  - Bayes-optimal (perfect belief over the revealed factor): 0.500 nats/tok
A model that merely predicts the marginal sits near 0.916; one that tracks the
latent state sits near 0.50. We require the model to be well below the marginal
before doing Jacobian analysis (plan 14.4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.context_hmm import ContextHMMConfig, ContextHMMDataset, \
    generate_dataset  # noqa: E402
from src.models.transformer import TransformerConfig  # noqa: E402
from src.training.train import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/susanket/text/jlens/datasets/ctxhmm_full")
    ap.add_argument("--model-out", default="/data/susanket/text/jlens/checkpoints/ctxhmm")
    ap.add_argument("--n-seqs", type=int, default=20000)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--persistence", type=float, default=0.85)
    ap.add_argument("--velocity", type=int, default=1)
    ap.add_argument("--n-latents", type=int, default=2)
    ap.add_argument("--n-contexts", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    # ---- 1. generate -------------------------------------------------------
    cfg = ContextHMMConfig(
        n_latents=a.n_latents, n_states=8, n_contexts=a.n_contexts,
        persistence=a.persistence, velocity=a.velocity, diffusion=0.25,
        reveal=0.2, seq_len=a.seq_len, n_seqs=a.n_seqs, seed=a.seed,
    )
    print("Generating context HMM dataset ...")
    paths = generate_dataset(cfg, a.out)
    print("saved:", paths)

    train_ds = ContextHMMDataset.load(paths["train"])
    val_ds = ContextHMMDataset.load(paths["val"])
    test_ds = ContextHMMDataset.load(paths["test"])
    print(f"train={train_ds.n_seqs} val={val_ds.n_seqs} test={test_ds.n_seqs} "
          f"vocab={cfg.vocab_size} seq_len={cfg.seq_len}")
    print("train contexts:", np.unique(train_ds.contexts, return_counts=True))

    # ---- 2. train ----------------------------------------------------------
    tcfg = TransformerConfig(
        d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
        d_mlp=max(a.d_model * 4, 256), vocab_size=cfg.vocab_size,
        context_len=cfg.seq_len, dropout=0.1,
    )
    print("Training ...")
    res = train(tcfg, train_ds, val_ds, Path(a.model_out), epochs=a.epochs,
                batch_size=a.batch_size, lr=a.lr, seed=a.seed, device=a.device)
    best = res["best_val_loss"]
    print(f"\nbest val loss = {best:.4f} nats/token")
    print(f"  uniform/marginal baseline = 0.916")
    print(f"  Bayes-optimal (perfect)   = 0.500")
    verdict = "LEARNED (well below marginal)" if best < 0.85 else \
              ("PARTIAL" if best < 0.916 else "NOT LEARNING (at marginal)")
    print(f"  verdict: {verdict}")

    # ---- 3. test -----------------------------------------------------------
    from src.training.train import _evaluate
    from src.models.transformer import SmallTransformer
    ckpt = torch.load(Path(a.model_out) / "best.pt", map_location=a.device,
                      weights_only=False)
    model = SmallTransformer(TransformerConfig(**ckpt["config"])).to(a.device)
    model.load_state_dict(ckpt["state_dict"])
    t_loss, t_acc = _evaluate(model, test_ds, tcfg, a.device)
    print(f"test loss = {t_loss:.4f} nats/token  acc = {t_acc:.4f}")
    with open(Path(a.model_out) / "summary.json", "w") as f:
        json.dump(dict(best_val_loss=best, test_loss=t_loss, test_acc=t_acc,
                       config=cfg.to_dict()), f, indent=2)


if __name__ == "__main__":
    main()
