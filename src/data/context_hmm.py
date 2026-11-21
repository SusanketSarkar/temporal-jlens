"""Context-key HMM dataset for the context-coherence experiment (plan Exp 6 / H6).

Design
------
We extend the base HMM (plan 3.1) with a *context key* and a *context-dependent
observation channel* so that the same latent information has a different
downstream effect depending on the context. This is the controlled setting in
which global (across-context) Jacobian averaging can *cancel* directions that
are strong within individual contexts.

Setup
-----
- ``n_latents`` independent latent factors (default 2), each with ``n_states``
  states, evolving with the same persistence / velocity / diffusion dynamics as
  the base HMM.
- ``n_contexts`` context conditions (default 2), labelled ``c in {0, 1}``.
- A context key token is prepended at position 0 of every sequence.
- The observation channel at positions 1..T-1 reveals the state of the latent
  factor selected by the context: **context ``c`` reveals factor ``c``**
  (with reveal probability ``epsilon``; otherwise MISSING).

Consequence (what makes this a genuine context-dependence test): in context A
the downstream output is driven by factor A's latent state, while in context B
it is driven by factor B's latent state. A direction in the residual stream that
encodes factor A therefore has a *strong* downstream effect in context A and a
*weak* one in context B. The globally-averaged Jacobian mixes the two contexts
and should dilute both context-specific directions, whereas the per-context
Jacobians recover them. This is exactly the cancellation H6 asks us to measure.

Token vocabulary
----------------
- ``0 .. n_states-1`` : revealed latent state value
- ``n_states``        : MISSING (unrevealed observation)
- ``n_states+1+c``    : context key K_c, for c in {0..n_contexts-1}

So ``vocab_size = n_states + 1 + n_contexts``. Position 0 always holds a
context key; positions 1..T-1 hold observation tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


MISSING = -1  # sentinel for an unrevealed observation


@dataclass
class ContextHMMConfig:
    """Configuration for the context-key HMM generator (H6)."""

    n_latents: int = 2
    n_states: int = 8
    n_contexts: int = 2
    persistence: float = 0.85
    velocity: int = 1
    diffusion: float = 0.25
    reveal: float = 0.2
    seq_len: int = 192
    n_seqs: int = 100_000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_states < 2:
            raise ValueError("n_states must be >= 2")
        if self.n_contexts < 1:
            raise ValueError("n_contexts must be >= 1")
        if self.n_contexts > self.n_latents:
            raise ValueError("n_contexts cannot exceed n_latents (each context "
                             "reveals a distinct factor)")
        if not (0.0 <= self.persistence <= 1.0):
            raise ValueError("persistence must be in [0, 1]")
        if not (0.0 <= self.diffusion <= 1.0):
            raise ValueError("diffusion must be in [0, 1]")
        if not (0.0 <= self.reveal <= 1.0):
            raise ValueError("reveal must be in [0, 1]")
        if self.seq_len < 3:
            raise ValueError("seq_len must be >= 3 (1 context key + >=2 obs)")
        self._persistence = self._broadcast(self.persistence, self.n_latents,
                                            "persistence")
        self._velocity = self._broadcast(self.velocity, self.n_latents, "velocity")

    @staticmethod
    def _broadcast(value, n, name: str):
        if np.isscalar(value):
            return [float(value)] * n
        value = list(value)
        if len(value) != n:
            raise ValueError(f"{name} must be a scalar or length {n}; got {len(value)}")
        return [float(v) for v in value]

    @property
    def persistence_list(self) -> list[float]:
        return list(self._persistence)

    @property
    def velocity_list(self) -> list[int]:
        return [int(v) for v in self._velocity]

    @property
    def missing_token(self) -> int:
        return self.n_states

    def context_key_token(self, c: int = 0) -> int:
        return self.n_states + 1 + c

    @property
    def vocab_size(self) -> int:
        return self.n_states + 1 + self.n_contexts

    def to_dict(self) -> dict:
        from dataclasses import asdict
        d = asdict(self)
        d["persistence_list"] = self.persistence_list
        d["velocity_list"] = self.velocity_list
        d["vocab_size"] = self.vocab_size
        d["missing_token"] = self.missing_token
        d["context_keys"] = [self.context_key_token(c) for c in range(self.n_contexts)]
        return d


class ContextHMMDataset:
    """A batch of context-key HMM trajectories with ground-truth latents."""

    def __init__(self, config: ContextHMMConfig, tokens: np.ndarray,
                 latents: np.ndarray, contexts: np.ndarray):
        self.config = config
        self.tokens = tokens          # [n_seqs, seq_len]
        self.latents = latents        # [n_latents, n_seqs, seq_len]
        self.contexts = contexts      # [n_seqs] in {0..n_contexts-1}

    @property
    def n_seqs(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.tokens.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.config.vocab_size)

    def indices_for_context(self, c: int) -> np.ndarray:
        """Sequence indices belonging to context ``c``."""
        return np.where(self.contexts == c)[0]

    # ---- serialization -----------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            tokens=self.tokens,
            latents=self.latents,
            contexts=self.contexts,
            config=json.dumps(self.config.to_dict()).encode("utf-8"),
        )

    @staticmethod
    def load(path: str | Path) -> "ContextHMMDataset":
        with np.load(str(path), allow_pickle=False) as z:
            tokens = z["tokens"]
            latents = z["latents"]
            contexts = z["contexts"]
            cfg_raw = z["config"]
        if isinstance(cfg_raw, np.ndarray):
            cfg_raw = cfg_raw.item() if cfg_raw.dtype == object else cfg_raw.tobytes()
        cfg = json.loads(bytes(cfg_raw).decode("utf-8"))
        keep = {"n_latents", "n_states", "n_contexts", "persistence", "velocity",
                "diffusion", "reveal", "seq_len", "n_seqs", "seed"}
        cfg = ContextHMMConfig(**{k: cfg[k] for k in keep})
        return ContextHMMDataset(cfg, tokens, latents, contexts)


def generate_context_trajectories(
        config: ContextHMMConfig,
        n_seqs: Optional[int] = None,
        rng: Optional[np.random.Generator] = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate context-key HMM trajectories.

    Returns
    -------
    tokens   : ``[n_seqs, seq_len]`` int64 (position 0 = context key)
    latents  : ``[n_latents, n_seqs, seq_len]`` int64 ground truth (all factors)
    contexts : ``[n_seqs]`` int64 in ``{0..n_contexts-1}``
    """
    if rng is None:
        rng = np.random.default_rng(config.seed)
    n_seqs = n_seqs if n_seqs is not None else config.n_seqs
    T = config.seq_len
    n_lat = config.n_latents
    n_states = config.n_states
    lam = config.persistence_list
    vel = config.velocity_list
    q = config.diffusion
    eps = config.reveal

    # ---- latent trajectories (all factors, per-sequence, independent) -------
    latents = np.zeros((n_lat, n_seqs, T), dtype=np.int64)
    latents[:, :, 0] = rng.integers(0, n_states, size=(n_lat, n_seqs))
    for i in range(n_lat):
        X = latents[i].copy()
        cur = X[:, 0].astype(np.int64)
        for t in range(1, T):
            evolve = rng.random((n_seqs,)) < lam[i]
            D = np.where(rng.random((n_seqs,)) < q,
                         rng.integers(-1, 2, size=(n_seqs,)), 0)
            next_evolve = (cur + vel[i] + D) % n_states
            next_reset = rng.integers(0, n_states, size=(n_seqs,))
            cur = np.where(evolve, next_evolve, next_reset).astype(np.int64)
            X[:, t] = cur
        latents[i] = X

    # ---- context assignment (balanced) --------------------------------------
    # Assign contexts in a balanced way: sequence s -> context (s % n_contexts).
    # This guarantees equal context sizes and is deterministic given n_seqs.
    n_ctx = config.n_contexts
    contexts = np.arange(n_seqs) % n_ctx

    # ---- context-dependent observation channel ------------------------------
    # context c reveals factor c. Build the observation token per position.
    tokens = np.zeros((n_seqs, T), dtype=np.int64)
    # position 0: context key
    tokens[:, 0] = config.missing_token + 1 + contexts
    for t in range(1, T):
        for c in range(n_ctx):
            sel = contexts == c
            if not np.any(sel):
                continue
            factor = c  # context c reveals factor c
            revealed = rng.random((n_seqs,)) < eps
            state_at_t = latents[factor][:, t]  # [n_seqs]
            obs = np.full((n_seqs,), config.missing_token, dtype=np.int64)
            obs[revealed] = state_at_t[revealed]
            tokens[sel, t] = obs[sel]
    return tokens, latents, contexts


def make_splits(dataset: ContextHMMDataset, train_frac: float = 0.8,
                val_frac: float = 0.1,
                seed: Optional[int] = None) -> dict[str, "ContextHMMDataset"]:
    """Split along the SEQUENCE axis, keeping whole trajectories intact and
    (importantly) keeping each context's share represented in every split."""
    seed = dataset.config.seed if seed is None else seed
    rng = np.random.default_rng(seed + 1)
    out = {}
    for name, frac in (("train", train_frac), ("val", val_frac),
                       ("test", 1.0 - train_frac - val_frac)):
        idx = []
        for c in range(dataset.config.n_contexts):
            c_idx = dataset.indices_for_context(c)
            perm = c_idx[rng.permutation(len(c_idx))]
            n_take = int(round(frac * len(c_idx)))
            idx.append(perm[:n_take])
        idx = np.concatenate(idx) if idx else np.array([], dtype=np.int64)
        out[name] = ContextHMMDataset(
            dataset.config,
            dataset.tokens[idx],
            dataset.latents[:, idx],
            dataset.contexts[idx],
        )
    return out


def generate_dataset(config: ContextHMMConfig, out_dir: str | Path,
                     splits: bool = True,
                     train_frac: float = 0.8, val_frac: float = 0.1
                     ) -> dict[str, str]:
    """Generate and serialize a context-key HMM dataset."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens, latents, contexts = generate_context_trajectories(config)
    ds = ContextHMMDataset(config, tokens, latents, contexts)
    paths: dict[str, str] = {}
    if splits:
        for name, part in make_splits(ds, train_frac, val_frac).items():
            p = out_dir / f"ctxhmm_{name}.npz"
            part.save(p)
            paths[name] = str(p)
    else:
        p = out_dir / "ctxhmm_full.npz"
        ds.save(p)
        paths["full"] = str(p)
    with open(out_dir / "config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)
    return paths


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seqs", type=int, default=2000)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--n-latents", type=int, default=2)
    ap.add_argument("--persistence", type=float, default=0.85)
    ap.add_argument("--velocity", type=int, default=1)
    ap.add_argument("--out", default="/data/susanket/text/jlens/datasets/ctxhmm_smoke")
    a = ap.parse_args()
    cfg = ContextHMMConfig(
        n_latents=a.n_latents, n_states=8, n_contexts=2,
        persistence=a.persistence, velocity=a.velocity, diffusion=0.25,
        reveal=0.2, seq_len=a.seq_len, n_seqs=a.n_seqs, seed=0,
    )
    paths = generate_dataset(cfg, a.out)
    print("saved:", paths)
    ds = ContextHMMDataset.load(paths["train"])
    print("train n_seqs", ds.n_seqs, "seq_len", ds.seq_len, "vocab", ds.vocab_size)
    print("contexts counts:", np.unique(ds.contexts, return_counts=True))
    print("sample row 0:", ds.tokens[0, :12], "(context key =", int(ds.tokens[0, 0]), ")")
    print("latent0 row  :", ds.latents[0, 0, :12])
    print("latent1 row  :", ds.latents[1, 0, :12])
