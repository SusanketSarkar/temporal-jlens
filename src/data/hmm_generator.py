"""Synthetic Hidden Markov Model dataset with known ground-truth latent states.

Generative process (per plan section 3.1, matching the HMM in Ostrow et al.
2026, "A Mathematical Theory of the Jacobian Lens"):

For each independent latent factor ``i`` with ``n_i`` states:

    X_{t+1}^{(i)} = X_t^{(i)} + v_i + D_t   (mod n_i)   with probability lambda_i
                  = U_t   (uniform over states)          with probability 1 - lambda_i

where ``v_i`` is the angular velocity (deterministic rotation per step), ``D_t``
is a local diffusion term (a +/-1 kick with probability ``q``), ``lambda_i`` is
the persistence, and ``U_t`` is a uniform replacement state.

Observation: for each factor ``i`` the state ``X_t^{(i)}`` is revealed with
probability ``epsilon``; otherwise a MISSING symbol is emitted. The per-factor
observations are combined into a single discrete token (mixed radix). The task
is next-token prediction.

The ground-truth latent trajectory ``X_t^{(i)}`` is stored for every factor and
time step, enabling ground-truth latent alignment (hypothesis H3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import numpy as np


MISSING = -1  # sentinel for an unrevealed observation (internal representation)


@dataclass
class HMMConfig:
    """Configuration for the synthetic HMM generator.

    Attributes
    ----------
    n_latents:
        Number of independent latent factors.
    n_states:
        Number of states per latent factor (``n_i``; assumed equal across factors).
    persistence:
        Persistence ``lambda``. Scalar or one value per latent factor.
    velocity:
        Angular velocity ``v`` per step. Scalar or one value per latent factor.
    diffusion:
        Probability ``q`` of a +/-1 diffusion kick on an evolve step.
    reveal:
        Per-factor reveal probability ``epsilon``.
    seq_len:
        Length of each generated trajectory (in tokens / time steps).
    n_seqs:
        Number of independent trajectories to generate.
    seed:
        RNG seed.
    """

    n_latents: int = 2
    n_states: int = 8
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
        if not (0.0 <= self.persistence <= 1.0):
            raise ValueError("persistence must be in [0, 1]")
        if not (0.0 <= self.diffusion <= 1.0):
            raise ValueError("diffusion must be in [0, 1]")
        if not (0.0 <= self.reveal <= 1.0):
            raise ValueError("reveal must be in [0, 1]")
        if self.seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        # Broadcast scalar hyper-params to per-latent lists.
        self._persistence = self._broadcast(self.persistence, self.n_latents, "persistence")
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
    def vocab_size(self) -> int:
        """Size of the combined-observation token vocabulary.

        Each factor contributes ``n_states`` revealed values plus one MISSING
        symbol, so the combined vocabulary is ``(n_states + 1) ** n_latents``.
        """
        return (self.n_states + 1) ** self.n_latents

    @property
    def theoretical_frequencies(self) -> list[float]:
        """Angular frequency (rad/token) of each latent factor's rotation.

        ``omega_i = 2*pi*v_i / n_states``. Used to pick the theoretically
        motivated frequency grid for the omega-J-lens.
        """
        return [2.0 * np.pi * (v % self.n_states) / self.n_states for v in self.velocity_list]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["persistence_list"] = self.persistence_list
        d["velocity_list"] = self.velocity_list
        d["vocab_size"] = self.vocab_size
        d["theoretical_frequencies"] = self.theoretical_frequencies
        return d


class HMMDataset:
    """A batch of independent HMM trajectories with ground-truth latents.

    Attributes
    ----------
    tokens:
        ``[n_seqs, seq_len]`` int64 combined-observation tokens in
        ``[0, vocab_size)``.
    latents:
        ``[n_latents, n_seqs, seq_len]`` int64 ground-truth latent states in
        ``[0, n_states)``.
    observations:
        ``[n_latents, n_seqs, seq_len]`` int8 per-factor observations in
        ``{-1 (MISSING), 0..n_states-1}``.
    config:
        The generating :class:`HMMConfig`.
    """

    def __init__(self, config: HMMConfig, tokens: np.ndarray, latents: np.ndarray,
                 observations: np.ndarray):
        self.config = config
        self.tokens = tokens
        self.latents = latents
        self.observations = observations

    @property
    def n_seqs(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.tokens.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.config.vocab_size)

    # ---- serialization -----------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            tokens=self.tokens,
            latents=self.latents,
            observations=self.observations,
            config=json.dumps(self.config.to_dict()).encode("utf-8"),
        )

    @staticmethod
    def load(path: str | Path) -> "HMMDataset":
        with np.load(str(path), allow_pickle=False) as z:
            tokens = z["tokens"]
            latents = z["latents"]
            observations = z["observations"]
            cfg_raw = z["config"]
        # Recover the config JSON whether it was stored as bytes, a 0-d object
        # array, or a uint8 array.
        if isinstance(cfg_raw, np.ndarray):
            if cfg_raw.dtype == object:
                cfg_raw = cfg_raw.item()
            else:
                cfg_raw = cfg_raw.tobytes()
        cfg = json.loads(bytes(cfg_raw).decode("utf-8"))
        # Rebuild the config from the stored dict. ``persistence`` / ``velocity``
        # are stored in their original scalar-or-list form.
        keep = {
            "n_latents", "n_states", "persistence", "velocity", "diffusion",
            "reveal", "seq_len", "n_seqs", "seed",
        }
        cfg_kwargs = {k: cfg[k] for k in keep}
        cfg = HMMConfig(**cfg_kwargs)
        return HMMDataset(cfg, tokens, latents, observations)


def generate_trajectories(config: HMMConfig, n_seqs: Optional[int] = None,
                          rng: Optional[np.random.Generator] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ``n_seqs`` independent HMM trajectories.

    Returns
    -------
    tokens : ``[n_seqs, seq_len]`` int64
    latents : ``[n_latents, n_seqs, seq_len]`` int64 ground truth
    observations : ``[n_latents, n_seqs, seq_len]`` int8 (with MISSING = -1)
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

    # ---- latent trajectories --------------------------------------------
    latents = np.zeros((n_lat, n_seqs, T), dtype=np.int64)
    observations = np.zeros((n_lat, n_seqs, T), dtype=np.int8)

    # initial states
    latents[:, :, 0] = rng.integers(0, n_states, size=(n_lat, n_seqs))

    for i in range(n_lat):
        # Vectorized evolution over (n_seqs, T-1) steps.
        X = latents[i].copy()  # [n_seqs, T]
        cur = X[:, 0].astype(np.int64)  # [n_seqs]
        for t in range(1, T):
            evolve = rng.random((n_seqs,)) < lam[i]
            # evolve step: cur + v + D
            D = np.where(rng.random((n_seqs,)) < q,
                         rng.integers(-1, 2, size=(n_seqs,)), 0)
            next_evolve = (cur + vel[i] + D) % n_states
            # reset step: uniform
            next_reset = rng.integers(0, n_states, size=(n_seqs,))
            cur = np.where(evolve, next_evolve, next_reset).astype(np.int64)
            X[:, t] = cur

        latents[i] = X

        # ---- observations (per-factor reveal) ---------------------------
        revealed = rng.random((n_seqs, T)) < eps
        obs = np.full((n_seqs, T), MISSING, dtype=np.int8)
        obs[revealed] = X[revealed].astype(np.int8)
        observations[i] = obs

    # ---- combine per-factor observations into a single token -------------
    tokens = combine_observations(observations, n_states)
    return tokens, latents, observations


def combine_observations(observations: np.ndarray, n_states: int) -> np.ndarray:
    """Map per-factor observations to a single mixed-radix token.

    ``observations``: ``[n_latents, n_seqs, T]`` in ``{-1, 0..n_states-1}``.
    MISSING (-1) is mapped to symbol ``n_states``; revealed value ``x`` maps to
    symbol ``x``. Token = sum_i sym_i * (n_states+1)**i.
    """
    n_lat, n_seqs, T = observations.shape
    base = n_states + 1
    symbols = observations.astype(np.int64) + 1  # -1 -> 0? no.
    # We want: revealed x -> symbol x (0..n_states-1); MISSING -> symbol n_states.
    sym = observations.copy().astype(np.int64)
    sym[sym == MISSING] = n_states  # MISSING becomes the top symbol
    tokens = np.zeros((n_seqs, T), dtype=np.int64)
    for i in range(n_lat):
        tokens = tokens + sym[i] * (base ** i)
    return tokens


def decode_token(token: int, n_states: int, n_latents: int) -> list[int]:
    """Inverse of :func:`combine_observations` for a single token.

    Returns a list of per-factor symbols in ``{0..n_states-1, n_states=MISSING}``.
    """
    base = n_states + 1
    out = []
    for i in range(n_latents):
        s = (token // (base ** i)) % base
        out.append(s if s < n_states else MISSING)
    return out


def make_splits(dataset: HMMDataset, train_frac: float = 0.8,
                val_frac: float = 0.1,
                seed: Optional[int] = None) -> dict[str, "HMMDataset"]:
    """Split a dataset into train/val/test along the SEQUENCE axis.

    Whole trajectories stay in one split (never split a trajectory across
    partitions), satisfying plan section 3.1.
    """
    seed = dataset.config.seed if seed is None else seed
    rng = np.random.default_rng(seed + 1)
    n = dataset.n_seqs
    perm = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    n_test = n - n_train - n_val
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    splits = {}
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        splits[name] = HMMDataset(
            dataset.config,
            dataset.tokens[idx],
            dataset.latents[:, idx],
            dataset.observations[:, idx],
        )
    return splits


def generate_dataset(config: HMMConfig, out_dir: str | Path,
                     splits: bool = True,
                     train_frac: float = 0.8, val_frac: float = 0.1) -> dict[str, str]:
    """Generate a full HMM dataset and serialize it to ``out_dir``.

    Returns a dict of split name -> saved path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens, latents, observations = generate_trajectories(config)
    ds = HMMDataset(config, tokens, latents, observations)
    paths: dict[str, str] = {}
    if splits:
        for name, part in make_splits(ds, train_frac, val_frac).items():
            p = out_dir / f"hmm_{name}.npz"
            part.save(p)
            paths[name] = str(p)
    else:
        p = out_dir / "hmm_full.npz"
        ds.save(p)
        paths["full"] = str(p)
    # Save config for traceability.
    with open(out_dir / "config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)
    return paths


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seqs", type=int, default=1000)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--n-latents", type=int, default=2)
    ap.add_argument("--persistence", type=float, default=0.85)
    ap.add_argument("--velocity", type=int, default=1)
    ap.add_argument("--out", type=str, default="/data/susanket/text/jlens/datasets/hmm_smoke")
    a = ap.parse_args()
    cfg = HMMConfig(
        n_latents=a.n_latents, n_states=8, persistence=a.persistence,
        velocity=a.velocity, diffusion=0.25, reveal=0.2, seq_len=a.seq_len,
        n_seqs=a.n_seqs, seed=0,
    )
    paths = generate_dataset(cfg, a.out)
    print("saved:", paths)
    ds = HMMDataset.load(paths["train"])
    print("train n_seqs", ds.n_seqs, "seq_len", ds.seq_len, "vocab", ds.vocab_size)
    print("sample token row:", ds.tokens[0, :12])
    print("latent0 row:", ds.latents[0, 0, :12])
    print("latent1 row:", ds.latents[1, 0, :12])
