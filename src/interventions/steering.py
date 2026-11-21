"""Causal interventions on intermediate residual-stream activations (Exp 7).

For a direction v (a right singular vector of a lens) and a source position t,
we intervene  h'_{ell,t} = h_{ell,t} + alpha * v  and measure the change in a
downstream quantity (the logit at a future position, or a probed latent state).
The first-order prediction from the lag Jacobian is  alpha * K_{ell,tau} v,
so we can report the linear-approximation error  (plan 7.7, Exp 7).
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def residual_at(model, x: torch.Tensor, ell: int) -> torch.Tensor:
    """h_{ell} for input x: [B, T, d]."""
    return model.forward_prefix(ell, x)


@torch.no_grad()
def logits_from(model, x: torch.Tensor, ell: int, t: int, v: torch.Tensor,
                alpha: float) -> torch.Tensor:
    """Logits at every position after adding alpha*v to h_{ell,t}."""
    h = model.forward_prefix(ell, x)
    if alpha != 0.0:
        h = h.clone()
        h[:, t, :] = h[:, t, :] + alpha * v
    h_L = model.forward_suffix(ell, h)
    return model.lm_head(h_L)


def intervention_effect(model, x: torch.Tensor, ell: int, t: int,
                        v: torch.Tensor, alpha: float, target_pos: int,
                        token: int | None = None) -> dict:
    """Measure the change at target_pos from an intervention of alpha*v at t.

    Returns the baseline and perturbed logits (at target_pos), the change, and
    (if token given) the change in log-probability of that token.
    """
    dev = x.device
    h = model.forward_prefix(ell, x)
    with torch.no_grad():
        base_logit = model.lm_head(model.forward_suffix(ell, h))[:, target_pos, :]
        h2 = h.clone()
        h2[:, t, :] = h2[:, t, :] + alpha * v
        pert_logit = model.lm_head(model.forward_suffix(ell, h2))[:, target_pos, :]
    change = (pert_logit - base_logit).cpu().numpy()[0]
    out = dict(base_logit=base_logit.cpu().numpy()[0].tolist(),
               pert_logit=pert_logit.cpu().numpy()[0].tolist(),
               change=change.tolist(),
               norm_change=float(np.linalg.norm(change)))
    if token is not None:
        base_lp = base_logit[0, token].item()
        pert_lp = pert_logit[0, token].item()
        # proper log-prob difference (log-softmax)
        import torch.nn.functional as F
        base_lsp = F.log_softmax(base_logit[0], dim=-1)[token].item()
        pert_lsp = F.log_softmax(pert_logit[0], dim=-1)[token].item()
        out["delta_logprob_token"] = pert_lsp - base_lsp
    return out


def linear_prediction_error(model, x: torch.Tensor, ell: int, t: int,
                            v: torch.Tensor, alpha: float, tau: int,
                            K_tau: np.ndarray, target_pos: int) -> dict:
    """Compare the actual change at t+tau to the first-order prediction alpha*K v.

    Returns relative error ||actual - alpha K v|| / ||alpha K v||.
    """
    eff = intervention_effect(model, x, ell, t, v, alpha, t + tau)
    actual = np.array(eff["change"])
    predicted = alpha * (K_tau @ v)
    denom = np.linalg.norm(predicted) + 1e-12
    rel = np.linalg.norm(actual - predicted) / denom
    return dict(relative_error=float(rel),
                actual_norm=float(np.linalg.norm(actual)),
                predicted_norm=float(np.linalg.norm(predicted)))
