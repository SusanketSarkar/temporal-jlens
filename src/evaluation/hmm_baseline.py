"""Bayes-optimal HMM filtering baseline for next-token prediction.

For the independent-factor HMM of plan section 3.1, the Bayes-optimal next-token
distribution factorizes over factors. This module computes, for every position,
the log-probability the optimal predictor assigns to the actual next token,
giving the irreducible (Bayes) cross-entropy lower bound that a well-trained
model should approach.

Factor-i HMM:
- States 0..n-1.
- Transition from s:
    (s + v + D) mod n  with prob lambda,  D in {0,+1,-1} w.p. {1-q, q/2, q/2}
    uniform state      with prob (1 - lambda)
- Emission of symbol o given state s:
    o == s            with prob eps
    MISSING           with prob (1 - eps)
    o != s            with prob 0
"""

from __future__ import annotations

import numpy as np

MISSING = -1


def transition_matrix(n_states: int, velocity: int, persistence: float,
                      diffusion: float) -> np.ndarray:
    """n x n transition matrix for one factor."""
    P = np.zeros((n_states, n_states))
    v = velocity % n_states
    lam = persistence
    q = diffusion
    for s in range(n_states):
        P[s, (s + v) % n_states] += lam * (1.0 - q)
        P[s, (s + v + 1) % n_states] += lam * q * 0.5
        P[s, (s + v - 1) % n_states] += lam * q * 0.5
        P[s, :] += (1.0 - lam) / n_states
    return P


def next_obs_distribution(prior: np.ndarray, eps: float, n_states: int) -> np.ndarray:
    """Distribution over the (n_states + 1) observation symbols given a prior
    over states. Index n_states is MISSING."""
    q = np.zeros(n_states + 1)
    q[:n_states] = prior * eps          # revealed state s has prob prior[s]*eps
    q[n_states] = 1.0 - eps             # MISSING (independent of state)
    z = q.sum()
    if z > 0:
        q = q / z
    return q


def posterior_update(prior: np.ndarray, obs_symbol: int, eps: float,
                     n_states: int) -> np.ndarray:
    """Update a state prior to a posterior given an observation symbol."""
    if obs_symbol == MISSING or obs_symbol >= n_states:
        # MISSING is independent of the state; posterior == prior.
        return prior
    likelihood = np.zeros(n_states)
    likelihood[obs_symbol] = eps
    posterior = prior * likelihood
    z = posterior.sum()
    if z < 1e-12:
        return prior
    return posterior / z


def bayes_next_token_logprob(
    observations: np.ndarray,
    n_states: int,
    persistence_list: list[float],
    velocity_list: list[int],
    diffusion: float,
    reveal: float,
) -> tuple[float, float]:
    """Compute the Bayes-optimal next-token log-prob (negative cross-entropy).

    Args:
        observations: ``[n_latents, n_seqs, T]`` per-factor symbols in
            ``{-1, 0..n_states-1}`` (MISSING = -1).
        n_states, persistence_list, velocity_list, diffusion, reveal: HMM params.

    Returns:
        (mean_neg_logprob, mean_top1_mass)
        mean_neg_logprob: average over (seq, t>=1) of -log P(actual token | history)
            -- the Bayes cross-entropy lower bound.
        mean_top1_mass: average probability mass on the correct token.
    """
    n_lat, n_seqs, T = observations.shape
    P = [transition_matrix(n_states, velocity_list[i], persistence_list[i], diffusion)
         for i in range(n_lat)]
    logprobs = []
    for seq in range(n_seqs):
        # Initial belief: uniform over states (prior before any observation).
        beliefs = [np.full(n_states, 1.0 / n_states) for _ in range(n_lat)]
        for t in range(1, T):
            total_logp = 0.0
            for i in range(n_lat):
                prior = beliefs[i] @ P[i]           # predict X_t
                q = next_obs_distribution(prior, reveal, n_states)
                sym = observations[i, seq, t]
                sym_idx = n_states if sym == MISSING else int(sym)
                total_logp += np.log(max(q[sym_idx], 1e-300))
                # update belief with the observation at t
                beliefs[i] = posterior_update(prior, int(sym), reveal, n_states)
            logprobs.append(total_logp)
    logprobs = np.array(logprobs)
    mean_neg_logprob = float(-logprobs.mean())
    mean_top1_mass = float(np.exp(logprobs).mean())
    return mean_neg_logprob, mean_top1_mass


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data.hmm_generator import HMMConfig, generate_trajectories
    cfg = HMMConfig(n_latents=2, n_states=8, persistence=0.85, velocity=1,
                    diffusion=0.25, reveal=0.2, seq_len=64, n_seqs=2000, seed=0)
    tokens, latents, obs = generate_trajectories(cfg)
    nll, top1 = bayes_next_token_logprob(
        obs, cfg.n_states, cfg.persistence_list, cfg.velocity_list,
        cfg.diffusion, cfg.reveal)
    print(f"Bayes cross-entropy lower bound: {nll:.4f} nats/token")
    print(f"Bayes top-1 mass on correct token: {top1:.4f}")
    print(f"Uniform baseline cross-entropy: {np.log(cfg.vocab_size):.4f} nats/token")
    print(f"(model should land between {nll:.3f} and {np.log(cfg.vocab_size):.3f})")
