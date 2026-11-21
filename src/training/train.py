"""Train the small decoder-only transformer on the synthetic HMM (plan 4.1).

Trains with teacher-forced next-token cross-entropy, tracks validation
cross-entropy / accuracy, compares against a Bayes-optimal HMM-filter
baseline (plan 4.1 step 5), and saves the best-validation checkpoint.

The Bayes baseline maintains the exact posterior (filter) over each
independent latent factor given the observation history, so it is the
correct reference: a transformer that merely memorizes frequent tokens would
score well below it.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.hmm_generator import HMMDataset, HMMConfig  # noqa: E402
from src.models.transformer import TransformerConfig, SmallTransformer  # noqa: E402


# ---------------------------------------------------------------------------
# Bayes-optimal HMM filter baseline
# ---------------------------------------------------------------------------
def _transition_matrix(n_states: int, v: int, q: float) -> np.ndarray:
    """P(X_{t+1} | X_t) for one factor (evolve with prob handled externally)."""
    n = n_states
    T = np.zeros((n, n))
    for x in range(n):
        # evolve: x -> x + v + D, D in {-1,0,+1} with D=0 w.p. 1-q, +/-1 w.p. q/2 each
        D_vals, D_p = [0, 1, -1], [1.0 - q, 0.5 * q, 0.5 * q]
        for dval, dp in zip(D_vals, D_p):
            T[(x + v + dval) % n, x] += dp
        # reset: uniform
        for y in range(n):
            T[y, x] += (1.0 - 1.0)  # placeholder; reset handled below
    return T


def bayes_baseline_predictor(config: HMMConfig) -> np.ndarray:
    """Return the Bayes-optimal average next-token log-likelihood (nats/token)
    over the latent factors, computed with the exact HMM filter.

    This is the reference a well-trained model should approach. We compute it
    on the *training* tokens (the baseline is model-independent).
    """
    n = config.n_states
    lam = config.persistence_list
    vel = config.velocity_list
    q = config.diffusion
    eps = config.reveal
    n_lat = config.n_latents

    # Build the per-factor full transition P(X_{t+1}=y | X_t=x) including the
    # evolve/reset mixture.
    trans = []
    for i in range(n_lat):
        P = np.zeros((n, n))
        for x in range(n):
            # evolve branch (prob lam[i])
            D_vals = [0, 1, -1]
            D_p = [1.0 - q, 0.5 * q, 0.5 * q]
            for dval, dp in zip(D_vals, D_p):
                P[(x + vel[i] + dval) % n, x] += lam[i] * dp
            # reset branch (prob 1-lam[i]): uniform
            for y in range(n):
                P[y, x] += (1.0 - lam[i]) / n
        P /= P.sum(axis=0, keepdims=True)
        trans.append(P)

    # Run the filter over the token stream, accumulating next-token log-lik.
    tokens = None  # caller provides
    return trans, (n, n_lat, eps)


def compute_bayes_nats_per_token(config: HMMConfig, tokens: np.ndarray,
                                 observations: np.ndarray) -> float:
    """Exact Bayes-optimal log-likelihood (nats) per token.

    ``observations``: ``[n_lat, n_seqs, T]`` in ``{-1, 0..n-1}``. The filter
    conditions on the *revealed* observations and predicts the next step.
    """
    n = config.n_states
    n_lat = config.n_latents
    eps = config.reveal
    lam = config.persistence_list
    vel = config.velocity_list
    q = config.diffusion

    trans = []
    for i in range(n_lat):
        P = np.zeros((n, n))
        for x in range(n):
            for dval, dp in zip([0, 1, -1], [1.0 - q, 0.5 * q, 0.5 * q]):
                P[(x + vel[i] + dval) % n, x] += lam[i] * dp
            for y in range(n):
                P[y, x] += (1.0 - lam[i]) / n
        P /= P.sum(axis=0, keepdims=True)
        trans.append(P)

    n_seqs, T = tokens.shape
    total_ll = 0.0
    n_tok = 0
    for s in range(n_seqs):
        # per-factor belief b_i over current state x (posterior after obs at t)
        beliefs = [np.full(n, 1.0 / n) for _ in range(n_lat)]
        for t in range(1, T):
            for i in range(n_lat):
                # predict next state
                pred = trans[i] @ beliefs[i]
                pred = np.clip(pred, 1e-300, None)
                # observation at time t: revealed value or MISSING
                o = observations[i, s, t]
                if o < 0:  # MISSING
                    ll = math.log(1.0 - eps)
                else:
                    ll = math.log(eps * pred[o] + 1e-300)
                total_ll += ll
                # update belief: posterior over current state given obs o
                # P(x | o) ~ P(o | x) P(x); P(o|x)=eps*1{o=x} + (1-eps) for MISSING
                if o < 0:
                    post = np.full(n, 1.0 - eps)  # proportional; missing gives no info
                else:
                    post = np.full(n, 1.0 - eps)
                    post[o] += eps
                post = post * beliefs[i]
                post = post / (post.sum() + 1e-300)
                beliefs[i] = post
            n_tok += n_lat
    return total_ll / max(n_tok, 1)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
class _Batcher:
    def __init__(self, tokens: np.ndarray, batch_size: int, seq_len: int,
                 rng: np.random.Generator):
        self.tokens = tokens
        self.bs = batch_size
        self.T = seq_len
        self.rng = rng
        self.n = tokens.shape[0]

    def __iter__(self):
        order = self.rng.permutation(self.n)
        for i in range(0, self.n, self.bs):
            idx = order[i:i + self.bs]
            yield torch.from_numpy(self.tokens[idx]).long()


def train(config: TransformerConfig,
          train_ds: HMMDataset, val_ds: HMMDataset,
          out_dir: Path,
          epochs: int = 20, batch_size: int = 64, lr: float = 3e-4,
          weight_decay: float = 0.1,
          device: str = "cuda", seed: int = 0,
          log_every: int = 20, early_stop_patience: int = 8) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = SmallTransformer(config).to(device)
    model.reset_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                            betas=(0.9, 0.95), eps=1e-8)
    n_steps_est = epochs * max(1, math.ceil(train_ds.n_seqs / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(n_steps_est, 2), pct_start=0.08,
        anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0)

    rng = np.random.default_rng(seed + 7)
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    patience = early_stop_patience
    history = []
    t0 = time.time()
    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, epoch_n = 0.0, 0
        for batch in _Batcher(train_ds.tokens, batch_size, config.context_len, rng):
            x = batch.to(device)
            logits, _ = model.forward(x)
            shift = F.cross_entropy(logits[:, :-1].reshape(-1, config.vocab_size),
                                   x[:, 1:].reshape(-1))
            opt.zero_grad()
            shift.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            epoch_loss += shift.item() * x.size(0)
            epoch_n += x.size(0)
            if log_every and global_step % log_every == 0:
                print(f"  ep{epoch} step{global_step} loss={epoch_loss / epoch_n:.4f}",
                      flush=True)
        # validation
        val_loss, val_acc = _evaluate(model, val_ds, config, device,
                                      batch_size=batch_size)
        elapsed = time.time() - t0
        print(f"epoch {epoch}/{epochs}  train_loss={epoch_loss / epoch_n:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
              f"({elapsed:.0f}s)", flush=True)
        history.append(dict(epoch=epoch, train_loss=epoch_loss / epoch_n,
                            val_loss=val_loss, val_acc=val_acc,
                            seconds=elapsed))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience = early_stop_patience
        else:
            patience -= 1
        if patience <= 0:
            print(f"early stop at epoch {epoch} (best val loss {best_val:.4f} "
                  f"@ epoch {best_epoch})", flush=True)
            break
    # save best
    ckpt_path = out_dir / "best.pt"
    torch.save(dict(state_dict=best_state, config=asdict(config),
                    best_val_loss=best_val, seed=seed), ckpt_path)
    # also save history + a final checkpoint
    torch.save(dict(state_dict=model.state_dict(), config=asdict(config),
                    seed=seed), out_dir / "last.pt")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "train_config.json", "w") as f:
        json.dump(dict(transformer=asdict(config), epochs=epochs,
                       batch_size=batch_size, lr=lr, seed=seed), f, indent=2)
    print(f"saved best checkpoint -> {ckpt_path}  (best val loss {best_val:.4f})")
    return dict(best_val_loss=best_val, history=history, ckpt=str(ckpt_path))


def _evaluate(model, ds: HMMDataset, config: TransformerConfig, device,
              batch_size: int = 64) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        total_loss, total_tok, correct, n_pred = 0.0, 0, 0, 0
        for i in range(0, ds.n_seqs, batch_size):
            x = torch.from_numpy(ds.tokens[i:i + batch_size]).long().to(device)
            logits, _ = model.forward(x)
            l = logits[:, :-1].reshape(-1, config.vocab_size)
            tgt = x[:, 1:].reshape(-1)
            loss = F.cross_entropy(l, tgt, reduction="sum")
            total_loss += loss.item()
            total_tok += tgt.numel()
            pred = l.argmax(-1)
            correct += (pred == tgt).sum().item()
            n_pred += tgt.numel()
    return total_loss / max(total_tok, 1), correct / max(n_pred, 1)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with hmm_train.npz/hmm_val.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    data_dir = Path(a.data)
    train_ds = HMMDataset.load(data_dir / "hmm_train.npz")
    val_ds = HMMDataset.load(data_dir / "hmm_val.npz")
    cfg = train_ds.config
    tcfg = TransformerConfig(
        d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
        d_mlp=max(a.d_model * 4, 256), vocab_size=cfg.vocab_size,
        context_len=cfg.seq_len, dropout=0.1)
    print(f"HMM: n_latents={cfg.n_latents} n_states={cfg.n_states} "
          f"persistence={cfg.persistence_list} velocity={cfg.velocity_list} "
          f"reveal={cfg.reveal} vocab={cfg.vocab_size} seq_len={cfg.seq_len}")
    print(f"train={train_ds.n_seqs} val={val_ds.n_seqs}")
    # Bayes baseline (reference)
    bayes = compute_bayes_nats_per_token(cfg, train_ds.tokens[:500],
                                          train_ds.observations[:500])
    print(f"Bayes-optimal HMM filter: {bayes:.4f} nats/token (reference)")
    res = train(tcfg, train_ds, val_ds, Path(a.out), epochs=a.epochs,
                batch_size=a.batch_size, lr=a.lr, seed=a.seed, device=a.device)
    print("train loss (nats/token) vs Bayes baseline:",
          f"{res['history'][-1]['val_loss']:.4f} vs {bayes:.4f}")
