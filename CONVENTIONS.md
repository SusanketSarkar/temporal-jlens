# Implementation Conventions (locked in before coding)

This file records the exact tensor shapes, indexing, and averaging conventions so
that no Jacobian definition is silently substituted later. Read before touching
`src/jacobian/`.

## 1. Residual-stream indexing

- `h_ell[t]`: residual stream at layer `ell`, token position `t` (0-indexed),
  shape `[d]`.
- Layer 0 = the input embedding output (before any block).
- Layer `L` = after the L-th block's sublayers, **before** the final norm and
  unembedding. This is the "final residual stream" used as the Jacobian target.
- A decoder block = RMSNorm -> causal attention -> +residual, then
  RMSNorm -> MLP -> +residual (pre-norm).

## 2. Lag-specific Jacobian

```
K_{ell,tau}(x, p) = d h_L[p+tau] / d h_ell[p]     in R^{d x d}
```
- `p` = source position, `tau >= 0` = lag, target position = `p + tau`.
- Causality: `d h_L[p'] / d h_ell[p] = 0` for `p' < p` (verified by test).

## 3. Lag-averaged Jacobian (the fundamental object)

```
Kbar_tau(ell) = E_{x, p : p+tau valid} [ K_{ell,tau}(x, p) ]
```
A single `d x d` matrix per lag `tau`. All lenses are functions of the
collection `{Kbar_tau}`. We accumulate these (plus per-sample norm stats for
coherence metrics) without storing individual `K` matrices.

## 4. Two standard-lens conventions (both implemented, both reported)

(a) **Plan finite-window mean (PRIMARY)**
```
J_{ell,H} = (1/H) * sum_{tau=0}^{H-1}  w_tau * Kbar_tau ,  Z_H = sum w_tau
```
Rectangular `w_tau=1` by default; Hann as robustness. This is the mean over
lags, mean over (x,p). Used for all horizon/frequency sweeps.

(b) **Anthropic reference (Experiment 0 reproduction)**
```
J_anthropic = (1/n_source) * sum_p sum_{p' >= p}  d h_L[p'] / d h_ell[p]
            = (1/n_valid) * sum_tau  N_tau * Kbar_tau
```
where `N_tau` = number of (x,p) pairs for which lag `tau` is valid.
This is a SUM over future targets, MEAN over source positions. It carries an
implicit recency weighting (small tau weighted ~ (T - tau) more) and its norm
grows with sequence length. We report (a) and (b) side by side and state that
they differ.

## 5. Frequency (omega) lens

```
J_{ell,H}(omega) = (1/Z_H) * sum_{tau=0}^{H-1} w_tau * e^{-i omega tau} * Kbar_tau
J_cos(omega) = (1/Z_H) * sum_tau w_tau cos(omega tau) Kbar_tau
J_sin(omega) = -(1/Z_H) * sum_tau w_tau sin(omega tau) Kbar_tau
```
- `omega` in rad/token. `omega=0` recovers (a).
- Real/imag components analysed separately; we do NOT take |J| entrywise.
- Complex SVD used where supported; else report real/imag SVDs separately and
  state they are not a full complex SVD.
- Theoretical HMM frequencies: `omega = 2*pi*v / n_states` for velocity `v`.

## 6. SVD and subspace metrics

- `J = U Sigma V^*`. Right singular vectors `v_i` = input (intermediate)
  directions; left `u_i` = output (final) directions.
- Subspace overlap of two k-dim subspaces:
  `O = (1/k) || V1^T V2 ||_F^2` and principal angles `cos = sv(V1^T V2)`.
- Latent alignment of top-k subspace `V^{(k)}` to latent basis `Q_i`:
  `A_i = (1/k) || (V^{(k)})^T Q_i ||_F^2`.
- Effective rank `r_eff = exp(-sum p_i log p_i)`, `p_i = sigma_i / sum sigma`.
- Stable rank `r_stable = ||J||_F^2 / ||J||_2^2`.

## 7. Ground-truth latent encoding direction Q_i

For latent factor `i`, `Q_i` = orthonormal basis for the column space of the
linear probe that decodes `X_t^{(i)}` from `h_ell[t]` (fit on held-out
sequences). This is the "linearly decodable latent subspace" at layer `ell`.
It is a proxy for the true latent-encoding subspace; we treat alignment with it
as the H3 test and note it is a linear-decodability ground truth.

## 8. Precision

- Model forward may run in fp32 (small model; no need for bf16).
- Jacobian accumulation and SVD always in fp32 (per plan 9.2).

## 9. Causality + validation gates (must pass before any experiment)

1. Shape: `K_{ell,tau}` is `[d, d]`.
2. Causal mask: `d h_L[p']/d h_ell[p] ~= 0` for `p' < p`.
3. Finite differences: `J v ~= (f(h+eps v) - f(h-eps v)) / (2 eps)`.
4. Zero frequency: `J(omega=0) == J_{ell,H}` (rectangular).
5. Fourier symmetry: `J(-omega) = conj(J(omega))`.
6. Reproducibility: same seed/checkpoint/config -> same matrices (within tol).
