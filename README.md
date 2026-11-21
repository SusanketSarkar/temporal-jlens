# Temporal Scales of Information Propagation

**Empirical study of frequency- and horizon-dependent Jacobian Lenses.**

This repository implements and evaluates the question: *does the way we aggregate the
Jacobian Lens over future token positions — the temporal horizon and the temporal
frequency — selectively reveal different internal representations?*

See [`plan.md`](plan.md) for the full research plan and
[`report/research_report.md`](report/research_report.md) for the final report.

---

## Results summary

| Experiment | Question | Status |
|------------|----------|--------|
| **H1** Horizon dependence | Does changing the window $H$ change the selected representations? | ✅ **Supported** — rank decreases with $H$; persistent latents gain alignment at long $H$, oscillatory latents peak at short $H$ |
| **H2** Frequency selectivity | Do $\omega$-J-lenses recover representations with matching token-position variation? | ✅ **Supported (strong)** — stationary factor peaks at $\omega=0$; $v=2$ factor peaks at $\omega=\pi/2$ (matches theory $\omega=2\pi v/n$) |
| **H3** Ground-truth alignment | Do lens right-singular vectors align with known latent directions? | ✅ **Supported** — 3–5× above random-subspace baseline; stationary-factor alignment rises with persistence (0.071 → 0.223 → 0.242 as $\lambda$ goes 0.70 → 0.85 → 0.95) |
| **H4** Causal relevance | Do selected directions have distinguishable causal effects? | ✅ **Supported (strong)** — J-lens leading direction has ~2× the causal effect of ground-truth and ~3–4× random directions, with a clear dose–response in $\lvert\alpha\rvert$ |
| **H5** Generalization | Do effects appear in a pretrained LLM (Pythia-160M)? | ✅ **Supported (qualitative)** — horizon- and frequency-dependent right-singular subspaces are measurably different on natural text (layers 3/6/9); same pipeline passes all correctness tests |
| **Exp 6** Context coherence | Does global averaging dilute context-specific directions? | ⚪ **Null** — per-context Jacobians are essentially identical to one another and to the global average at the leading directions |

All Jacobian computations pass the mandatory correctness tests (shape, causal masking,
finite differences, zero-frequency equivalence, Fourier symmetry, reproducibility) on
both the synthetic transformer and Pythia-160M.

---

## Repository layout

```
jlens/
├── plan.md                        # Full research plan (source of truth)
├── CONVENTIONS.md                 # Tensor shapes and averaging conventions
├── configs/                       # Experiment configurations (YAML defaults)
│   ├── hmm.yaml                   #   HMM dataset config (base condition)
│   ├── transformer.yaml           #   model + training config
│   ├── horizons.yaml              #   Experiment 1 (horizon sweep)
│   └── frequencies.yaml           #   Experiment 3 (frequency sweep)
├── src/
│   ├── data/                      # hmm_generator.py, context_hmm.py, fact_retrieval.py
│   ├── models/                    # transformer.py (small model), pretrained.py (Pythia)
│   ├── training/                  # train.py (training loop + Bayes baseline + evaluate)
│   ├── jacobian/                  # lag_jacobian.py, aggregation.py (lag/horizon/frequency)
│   ├── analysis/                  # experiments.py (Exp 0-3,5 pipeline)
│   ├── evaluation/                # metrics.py, alignment.py, subspace.py,
│   │                              #   latent_probes.py, hmm_baseline.py
│   ├── interventions/             # steering.py (causal interventions)
│   ├── visualization/             # plots.py (all figures)
│   └── utils/                     # seed.py, config.py (YAML), checkpoint.py
├── scripts/                       # Reproducible experiment entry points (see below)
├── tests/test_correctness.py      # Mandatory correctness tests (all 6 pass)
└── report/research_report.md      # Final research report
```

Heavy artefacts (datasets, checkpoints, lag aggregates, figures, logs) are stored under
`/data/susanket/text/jlens/`; code lives in this repository.

---

## Installation

```bash
pip install torch transformers numpy scipy matplotlib seaborn pyyaml tqdm pytest
```

CUDA is used for the Jacobian computations (FP32 aggregation and SVD).

---

## Reproduction

```bash
# Paths below are the defaults used in this run (heavy artefacts live under
# /data/susanket/text/jlens/). Adjust --data-root/--ckpt-root/--out to relocate.
ROOT=/data/susanket/text/jlens

# 1. Generate the base HMM dataset (train/val/test + ground-truth latent states)
python scripts/generate_data.py --config configs/hmm.yaml

# 2. Train the controlled transformer to near-Bayes performance
python scripts/train_hmm.py --config configs/transformer.yaml

# 3. MANDATORY correctness tests (shape, causal masking, finite differences,
#    zero-frequency equivalence, Fourier symmetry, reproducibility)
pytest tests/ -v

# 4. Compute lag-specific Jacobian aggregates K_{ell,tau} (layers 1-3)
python scripts/compute_lag_aggregates.py \
    --ckpt $ROOT/checkpoints/hmm_base_seed0 \
    --data $ROOT/datasets/hmm_base \
    --layers 1,2,3 \
    --out $ROOT/results/hmm_base/lag_agg_layer123.npz

# 5. Exp 0-3,5: standard J-lens + horizon sweep + frequency sweep + lag-resolved
python scripts/run_hmm_experiments.py \
    --ckpt $ROOT/checkpoints/hmm_base_seed0 \
    --data $ROOT/datasets/hmm_base \
    --lag-agg $ROOT/results/hmm_base/lag_agg_layer123.npz \
    --out $ROOT/results/hmm_base --layers 2

# 6. H4: causal interventions (dose-response, specificity, linear-regime error)
python scripts/run_interventions.py \
    --ckpt $ROOT/checkpoints/hmm_base_seed0 \
    --data $ROOT/datasets/hmm_base \
    --lag-agg $ROOT/results/hmm_base/lag_agg_layer123.npz \
    --out $ROOT/results/hmm_base --layer 2

# 7. Exp 4: persistence sweep (base = lambda 0.85; train 0.70 and 0.95)
python scripts/train_persistence_condition.py --persistence 0.7
python scripts/train_persistence_condition.py --persistence 0.95
python scripts/run_persistence_sweep.py --ell 2

# 8. Exp 5: angular-velocity sweep (base v=[0,2]; train v=1 and v=4)
python scripts/train_velocity_condition.py --velocity 1
python scripts/train_velocity_condition.py --velocity 4
python scripts/run_velocity_frequency.py

# 9. Exp 6: context-coherence sweep (train + analyse)
python scripts/train_context_hmm.py
python scripts/run_context_coherence.py

# 10. Cross-task: controlled fact retrieval (Dataset B, P0)
python scripts/run_fact_retrieval.py --n-examples 1500 --epochs 40 --layer 2

# 11. H5: Pythia-160M generalization (qualitative)
python scripts/run_pythia.py

# 12. Experimental-architecture figure (Figure 1)
python scripts/make_fig1.py
```

Every command saves its configuration, seed, dataset id, checkpoint, metrics, figures,
and logs automatically.

---

## Key outputs

- **Figures** (`/data/susanket/text/jlens/results/`):
  - `figures/fig1_architecture.png` — experimental architecture
  - `hmm_base/figures/fig2_horizon_spec_L2.png` — singular spectrum vs horizon
  - `hmm_base/figures/fig3_subspace_L2.png` — horizon subspace overlap heatmap
  - `hmm_base/figures/fig4_freq_align_L2.png` — frequency vs latent alignment (central result)
  - `hmm_base/figures/fig5_lag_L2.png` — lag-resolved magnitude/coherence
  - `persistence/fig6_persistence.png` — persistence vs alignment & spectrum
  - `velocity_sweep/fig7_velocity_frequency.png` — velocity → peak frequency
  - `hmm_base/figures/fig8_interventions.png` — causal intervention dose–response
  - `pythia/fig9_pythia_horizon.png` — Pythia-160M horizon/frequency subspaces
- **Metrics** (`results/hmm_base/{results.json, interventions.json}`,
  `persistence/persistence_sweep.json`, `velocity_sweep/velocity_freq.json`,
  `context_coherence/context_coherence.json`, `pythia/pythia_results.json`).

---

## References

1. Ostrow et al. (2026). *A Mathematical Theory of the Jacobian Lens.* arXiv:2610.31955.
2. Gurnee et al. (2026). *Verbalizable Representations Form a Global Workspace in Language Models.*
3. Belrose et al. (2023). *Eliciting Latent Predictions from Transformers with the Tuned Lens.* arXiv:2303.08112.
4. Biderman et al. (2023). *Pythia.* arXiv:2304.01373.
5. Anthropic. *jacobian-lens* (official reference implementation).
6. EleutherAI. *Pythia* model suite.
