# Research Plan: Temporal Scales of Information Propagation
## Investigating Frequency- and Horizon-Dependent Jacobian Lenses

**Project type:** Mechanistic Interpretability / Empirical Research  
**Duration:** Weekend hackathon  
**Primary framework:** PyTorch  
**Initial model:** Small decoder-only Transformer  
**Secondary model:** Pretrained Pythia-160M  
**Primary research area:** Jacobian Lens, representation dynamics, information propagation, interpretability

---

# 1. Research Objective

## 1.1 Central research question

Does the Jacobian Lens reveal different classes of internal representations depending on the temporal horizon and frequency over which downstream influence is measured?

More specifically:

1. Does averaging Jacobians over different future-token horizons preferentially reveal different internal representations?
2. Do frequency-selective Jacobian lenses reveal representations with different patterns of variation across token positions?
3. Can we relate the representations selected by these lenses to known ground-truth properties of the information being processed?
4. Do the representations identified by different lenses have different causal effects on downstream model behaviour?
5. Do the observations generalize from controlled synthetic transformers to pretrained language models?

## 1.2 Research motivation

The standard Jacobian Lens estimates how perturbations to an intermediate residual-stream representation influence downstream residual-stream representations.

The original formulation averages these Jacobians across prompts, source positions, and future target positions.

This averaging introduces an inductive bias: representations whose downstream effects are relatively consistent across token positions and contexts can survive the averaging operation more effectively than representations whose effects change rapidly or cancel across positions.

Ostrow et al. (2026), in *A Mathematical Theory of the Jacobian Lens*, formalize this through three properties:

- Magnitude: the strength of a perturbation's downstream effect.
- Lag coherence: the consistency of its effect across token-position offsets.
- Context coherence: the consistency of its effect across different contexts.

They also introduce \(\omega\)-J-lenses, which use frequency-selective filtering over token-position lags.

Our project will investigate these properties empirically, with particular attention to controlled information-persistence and frequency conditions.

**Important novelty constraint:** We are not claiming to introduce \(\omega\)-J-lenses or to be the first to study temporal scales in J-lenses. Those are already established in the October 2026 theoretical work. Our contribution should be an independent empirical evaluation, additional controlled tasks, causal validation, and potentially an extension to pretrained LLMs.

## 1.3 Primary hypotheses

**H1 — Horizon dependence**

Changing the maximum lag \(H\) used to construct the Jacobian changes the singular spectrum and the representations selected by the lens.

**H2 — Frequency selectivity**

Frequency-selective Jacobian lenses preferentially identify representations with corresponding patterns of variation across token positions.

In particular, zero-frequency averaging should favour slowly varying, lag-coherent responses, while nonzero frequencies can reveal oscillatory responses.

**H3 — Ground-truth alignment**

The right singular vectors of the filtered Jacobian should align with known latent representation directions in controlled synthetic tasks.

The degree of alignment should vary predictably with the persistence, oscillation frequency, and context dependence of the underlying latent information.

**H4 — Causal relevance**

Representations selected by different lenses should have distinguishable downstream causal effects.

**H5 — Generalization**

At least some horizon- and frequency-dependent effects should also be observable in a pretrained language model, although the exact patterns need not match the synthetic model.

---

# 2. Mathematical Formulation

This section is mandatory reading before implementation. The agent must not silently substitute one Jacobian definition for another.

## 2.1 Transformer notation

Consider a decoder-only transformer with \(L\) layers and residual dimension \(d\).

Let:

\[
h_{\ell,t}(x)\in\mathbb{R}^{d}
\]

denote the residual-stream activation at layer \(\ell\), token position \(t\), for input sequence \(x\).

Let:

\[
h_{L,t}(x)
\]

denote the final residual-stream representation at position \(t\).

For a causal transformer, a perturbation at position \(t\) cannot affect earlier positions.

Define the lag-specific Jacobian:

\[
\boxed{
K_{\ell,\tau}(x,t)
=
\frac{\partial h_{L,t+\tau}(x)}
{\partial h_{\ell,t}(x)}
}
\]

where:

\[
\tau\geq 0
\]

and:

\[
K_{\ell,\tau}\in\mathbb{R}^{d\times d}
\]

Interpretation:

- Input: a perturbation to the residual stream at layer \(\ell\), position \(t\).
- Output: its first-order effect on the final residual stream at position \(t+\tau\).

For any small perturbation \(\Delta h_{\ell,t}\):

\[
\Delta h_{L,t+\tau}
\approx
K_{\ell,\tau}\Delta h_{\ell,t}
\]

This is the fundamental object of the experiment.

## 2.2 Standard Jacobian Lens

The standard J-lens aggregates these Jacobians across prompts, source positions, and future-token positions.

A finite-window formulation is:

\[
\boxed{
J_{\ell,H}^{(0)}
=
\frac{1}{Z_H}
\sum_{\tau=0}^{H-1}
w_\tau
\mathbb{E}_{x,t}
\left[
K_{\ell,\tau}(x,t)
\right]
}
\]

where:

- \(H\): maximum included lag.
- \(w_\tau\): optional lag-window weighting.
- \(Z_H=\sum_{\tau=0}^{H-1}w_\tau\): normalization constant.

For a rectangular window:

\[
w_\tau=1
\]

The standard J-lens corresponds to zero-frequency aggregation over the selected future-position window, subject to the precise averaging convention in the reference implementation.

Use the mean rather than sum for the primary implementation. Report the convention explicitly.

## 2.3 Horizon-dependent Jacobians

We will construct several finite-window variants:

\[
J_{\ell,H}
=
\frac{1}{H}
\sum_{\tau=0}^{H-1}
\mathbb{E}_{x,t}[K_{\ell,\tau}(x,t)]
\]

Suggested horizons:

\[
H\in\{1,2,4,8,16,32,64\}
\]

This tests whether the representation selected by the Jacobian aggregation changes as more future-token positions are included.

However, this is not yet a complete temporal-frequency analysis.

Increasing \(H\) changes the window length, but does not independently isolate different frequencies.

## 2.4 Frequency-dependent Jacobian Lens

The more interesting extension is to apply a Fourier filter over token-position lag.

Define:

\[
\boxed{
J_{\ell,H}(\omega)
=
\frac{1}{Z_H}
\sum_{\tau=0}^{H-1}
w_\tau e^{-i\omega\tau}
\mathbb{E}_{x,t}[K_{\ell,\tau}(x,t)]
}
\]

where:

\[
\omega\in[-\pi,\pi]
\]

The unit of frequency is radians per token position.

At:

\[
\omega=0
\]

we recover the ordinary zero-frequency aggregation.

At nonzero frequencies, we weight lagged responses according to their oscillatory structure.

A simple illustrative response:

\[
K_{\ell,\tau}\propto e^{i\theta\tau}
\]

will contribute most strongly when the filter frequency matches its oscillation frequency.

Theoretical work shows that ordinary averaging preferentially preserves slowly varying responses, while frequency modulation can reveal other lag-coherence structures.

### Real-valued implementation

Since the Fourier-filtered Jacobian can be complex-valued, implement its real and imaginary components separately:

\[
J_{\ell,H}^{\cos}(\omega)
=
\frac{1}{Z_H}
\sum_{\tau}
w_\tau\cos(\omega\tau)
\mathbb{E}[K_{\ell,\tau}]
\]

\[
J_{\ell,H}^{\sin}(\omega)
=
-\frac{1}{Z_H}
\sum_{\tau}
w_\tau\sin(\omega\tau)
\mathbb{E}[K_{\ell,\tau}]
\]

These should be analysed separately initially.

Do not combine them arbitrarily or take the absolute value of individual Jacobian entries.

For the complex matrix, use a complex SVD if supported. Otherwise, report real and imaginary component results separately and clearly state that they are not equivalent to a full complex SVD.

### Frequency grid

For a finite window, use both:

1. A standard DFT grid:

\[
\omega_k=\frac{2\pi k}{H}
\]

2. A small set of theoretically motivated frequencies corresponding to the known latent dynamics.

The DFT grid is useful for consistent spectral analysis. The theoretically motivated frequencies are useful for testing whether the lens recovers known latent oscillations.

Do not compare frequency peaks from different window lengths without accounting for their different frequency resolutions.

## 2.5 Windowing

Test at least two window functions:

**Rectangular window**

\[
w_\tau=1
\]

**Hann window**

\[
w_\tau=
\frac{1}{2}
\left(
1-\cos\frac{2\pi\tau}{H-1}
\right)
\]

The Hann window reduces edge effects but changes the effective weighting of different lags.

Use rectangular windows as the primary baseline.

Use Hann as a robustness experiment.

## 2.6 Singular Value Decomposition

For every constructed Jacobian:

\[
J_{\ell,H}(\omega)=U\Sigma V^*
\]

where:

\[
U=[u_1,\ldots,u_d]
\]

\[
V=[v_1,\ldots,v_d]
\]

\[
\Sigma=\operatorname{diag}(\sigma_1,\ldots,\sigma_d)
\]

Interpretation:

- \(v_i\): input directions in the intermediate residual stream.
- \(u_i\): output directions in the final residual stream.
- \(\sigma_i\): strength of the linear transport along that input-output direction.

The right singular vectors are particularly important because they identify which intermediate directions are strongly read by downstream computation under the chosen aggregation.

We will use them to compare against ground-truth latent representation directions.

---

# 3. Dataset Strategy

We should not spend the entire weekend building a complicated dataset.

Use a combination of existing resources and a controlled synthetic generator.

The primary dataset must offer known ground-truth representations.

## 3.1 Dataset A: Synthetic Hidden Markov Model (Primary)

**Priority: P0**

This should be the primary experimental environment.

The October 2026 J-lens theory paper already uses an HMM with independent latent states, controlled persistence, angular velocity, and partial observations.

We should study and reproduce its task formulation rather than invent an unrelated benchmark.

### Generative process

Define a latent variable:

\[
X_t^{(i)}\in\{0,\ldots,n_i-1\}
\]

for latent factor \(i\).

Its evolution follows:

\[
X_{t+1}^{(i)}
=
\begin{cases}
X_t^{(i)}+v_i+D_t \pmod{n_i},
& \text{with probability }\lambda_i\\
U_t,
& \text{with probability }1-\lambda_i
\end{cases}
\]

where:

- \(\lambda_i\): persistence.
- \(v_i\): angular velocity.
- \(D_t\): local diffusion.
- \(U_t\): uniformly sampled replacement state.

The model only observes the latent state with probability:

\[
P(B_t=1)=\epsilon
\]

Otherwise, it receives an observation-missing token.

Combine latent observations into a discrete token vocabulary.

The task is next-token prediction.

### Why this dataset?

We know the underlying latent state.

We can therefore test whether J-lens singular directions recover the representations encoding those states.

We also have independent parameters controlling persistence and lag coherence.

### Experimental parameters

Use:

| Parameter | Suggested values |
|---|---|
| Latent state size | 8 |
| Number of latents | 2–3 |
| Persistence \(\lambda\) | 0.70, 0.85, 0.95 |
| Velocity \(v\) | 0, 1, 2, 4 |
| Diffusion \(q\) | 0.25 |
| Reveal probability \(\epsilon\) | 0.2 |
| Sequence length | 192 |
| Training examples | 50k–100k initially |

The original theory paper uses larger training runs and more seeds. These values are hackathon-scale starting points, not a claim of exact reproduction.

### Required splits

- Training: 80%.
- Validation: 10%.
- Testing: 10%.

Generate sequences independently, ensuring that the same underlying trajectory is not split across partitions.

### Dataset generator requirements

Create:

`src/data/hmm_generator.py`

It must support:

- Independent latent variables.
- Adjustable persistence.
- Adjustable angular velocity.
- Adjustable reveal probability.
- Adjustable diffusion.
- Sequence generation.
- Ground-truth latent-state export.
- Fixed random seeds.
- Train/validation/test splits.
- Dataset serialization.

Export both token sequences and latent-state arrays.

Do not rely on token strings alone; ground-truth state labels are essential for evaluation.

## 3.2 Dataset B: Controlled Fact Retrieval

**Priority: P0**

This is an additional task designed to connect the mathematical experiments to a familiar language-model memory problem.

Generate sequences such as:

```text
Alice owns a red car.
The weather today is sunny.
Bob likes chocolate.
The train arrived late.
What colour is Alice's car?
```

Answer: Red.

Control the distance between the fact and the query.

Suggested distances:

\[
d\in\{4,8,16,32,64,128\}
\]

Also vary:

- Number of distractors.
- Number of entities.
- Number of facts.
- Whether a fact is updated.
- Whether facts contradict each other.
- Whether the queried entity is mentioned repeatedly.

### Conditions

1. Short-distance retrieval.
2. Medium-distance retrieval.
3. Long-distance retrieval.
4. Retrieval with distractors.
5. Retrieval after an update.
6. Retrieval with conflicting facts.
7. Irrelevant information inserted between fact and query.

### Dataset generation instructions

Create a deterministic generator with templates and randomized content.

Use separate vocabularies for entities, attributes, values, and distractors.

Generate examples from a structured record first, then serialize them into text.

For each example, save:

- Source fact token span.
- Entity.
- Attribute.
- Attribute value.
- Query token position.
- Correct answer.
- Distance between source and query.
- Number of distractors.
- Whether the fact was updated.
- Whether the example contains contradictory facts.

The generator must also support counterfactual pairs.

For example:

```text
Example A:
Alice owns a red car.
What colour is Alice's car?
Answer: red.

Example B:
Alice owns a blue car.
What colour is Alice's car?
Answer: blue.
```

The examples should differ only in the relevant fact value wherever possible.

This makes causal and representation comparisons substantially cleaner.

### Ground truth

For every example, store all source and query annotations.

Ensure that no entity or attribute assignment leaks between training and testing.

### What to verify

Before training, run dataset checks:

1. Every question has exactly one valid answer.
2. Every answer is supported by the relevant fact.
3. Distractors do not accidentally introduce the correct answer.
4. Updated facts override previous facts according to the task definition.
5. Token-position distances are calculated after tokenization, not estimated from word counts.
6. Train and test splits do not share identical templates and fact assignments.

## 3.3 Existing Dataset C: bAbI

**Priority: P1**

Dataset: [Facebook bAbI Tasks](https://research.facebook.com/publications/towards-ai-complete-question-answering-a-set-of-prerequisite-toy-tasks/).

bAbI contains synthetic question-answering tasks, including supporting-fact reasoning.

Useful tasks include:

- Two supporting facts.
- Three supporting facts.
- Yes/no questions.
- Basic temporal reasoning.
- Deduction.
- Counting.

Use this as an external validation benchmark.

It is not a replacement for the controlled HMM because its underlying latent dynamics are not as directly controllable.

The key evaluation should be on examples where the supporting-fact locations are known or can be reliably annotated.

## 3.4 Existing Dataset D: WikiText-103

**Priority: P1**

Dataset: [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).

Purpose:

Test whether the findings from synthetic tasks transfer to ordinary natural-language sequences.

Use a small subset of validation and test text.

Do not attempt to train a language model from scratch on WikiText during the hackathon.

Instead:

- Load a pretrained model.
- Sample sequences.
- Compute lag-specific Jacobians.
- Analyse singular spectra.
- Compare frequency-specific representations.

This dataset does not provide semantic ground truth for individual hidden representations, so treat it as exploratory analysis.

## 3.5 Existing Dataset E: LongBench

**Priority: P2**

Dataset: [LongBench](https://github.com/THUDM/LongBench).

Purpose:

Potential external evaluation of long-context retrieval and reasoning.

Relevant task categories include:

- Single-document QA.
- Multi-document QA.
- Retrieval.
- Summarization.

Use only a small subset if compute permits.

The benchmark is not designed specifically for Jacobian Lens analysis, so it should not become a prerequisite for the primary research claims.

## 3.6 Final dataset priority

| Dataset | Role | Priority |
|---|---|---|
| Synthetic HMM | Ground-truth latent dynamics | P0 |
| Synthetic fact retrieval | Controlled memory and distance | P0 |
| bAbI | Existing reasoning benchmark | P1 |
| WikiText-103 | Natural-language calibration | P1 |
| LongBench | Long-context exploratory evaluation | P2 |

**Do not attempt all five if time is limited.** HMM plus fact retrieval is the minimum viable research dataset.

---

# 4. Model Architecture

We need two model settings.

## 4.1 Model A: Small controlled transformer

**Priority: P0**

Train a small decoder-only transformer on the synthetic HMM.

Suggested configuration:

| Parameter | Value |
|---|---:|
| Layers | 4 |
| Hidden dimension | 128 |
| Attention heads | 4 |
| Head dimension | 32 |
| MLP dimension | 512 |
| Vocabulary | Generated from HMM |
| Context length | 192 |
| Positional encoding | RoPE |
| Normalization | RMSNorm or LayerNorm |
| Objective | Next-token cross-entropy |

Train until validation performance approaches the Bayes-optimal predictor.

This matters. A poorly trained model may not encode the latent information in the way the task requires.

### Model training procedure

1. Generate training, validation, and test trajectories.
2. Train using teacher-forced next-token prediction.
3. Record validation cross-entropy at regular intervals.
4. Evaluate next-token accuracy on held-out trajectories.
5. Compare against a Bayes-optimal predictor or an appropriate HMM filtering baseline.
6. Save the best validation checkpoint.
7. Evaluate the saved checkpoint on the test split.

The Bayes-optimal comparison is particularly useful for the HMM. A model that merely memorizes common observations is not sufficient.

### Model variants

Train at least three seeds if time allows.

For the minimum implementation, one seed is sufficient to validate the pipeline, but not to make robust claims about generalization across training runs.

## 4.2 Model B: Pretrained Pythia-160M

**Priority: P1**

Use:

[EleutherAI/Pythia-160M](https://huggingface.co/EleutherAI/pythia-160m).

Why Pythia?

- Open weights.
- Publicly documented architecture.
- Small enough for exploratory analysis.
- Designed with interpretability research in mind.
- Available training checkpoints.

See [Pythia repository](https://github.com/EleutherAI/pythia).

Start with a pretrained checkpoint.

Do not fine-tune it initially.

Use it to investigate:

1. Whether horizon-dependent Jacobian spectra change across layers.
2. Whether frequency filtering produces distinct singular subspaces.
3. Whether different directions correlate with different language contexts.
4. Whether the resulting directions have measurable causal effects.

This experiment is important for checking whether the synthetic findings are specific to the toy task.

---

# 5. Experimental Matrix

The following experiments should be implemented in order.

## Experiment 0: Reproduce the Standard Jacobian Lens

**Priority: P0 — Mandatory**

Before extending anything, reproduce the ordinary J-lens.

### What to run

1. Load the small transformer.
2. Capture residual-stream activations.
3. Select representative layers.
4. Compute the Jacobian from intermediate residual streams to final residual streams.
5. Aggregate over prompts, positions, and future lags.
6. Perform SVD.
7. Implement the lens readout.
8. Compare against ordinary logit lens.

Use the same held-out sequences for every comparison.

Start with one or two layers and a small number of sequences. Only increase the sample count after the pipeline has passed correctness checks.

### What to record

For each layer:

- Jacobian matrix.
- Matrix Frobenius norm.
- Spectral norm.
- Singular values.
- Effective rank.
- Stable rank.
- Top right singular vectors.
- Top left singular vectors.
- Top-token readouts.
- Computation time and memory usage.

### What to look for

- Are the singular values strongly concentrated or relatively distributed?
- Does the leading subspace remain stable across independent batches?
- Does the J-lens differ meaningfully from the ordinary logit lens?
- Are there directions with strong downstream influence but weak ordinary logit-lens visibility?
- Does the result change substantially across layers?

### Required correctness checks

The implementation must pass finite-difference validation and produce stable results across repeated batches.

Do not proceed if the basic Jacobian calculation is incorrect.

**Acceptance criterion:** The agent must be able to reproduce the same standard J-lens matrix from the same checkpoint, inputs, and configuration.

## Experiment 1: Horizon Sweep

**Priority: P0 — Mandatory**

Research question:

Does changing the future-position window alter the internal directions selected by the Jacobian Lens?

Construct:

\[
J_{\ell,H}
\]

for:

\[
H\in\{1,2,4,8,16,32,64\}
\]

Use identical prompt samples across all horizon conditions.

This is important because different prompt samples could otherwise explain the differences.

### What to run

For each selected transformer layer:

1. Compute the lag-specific Jacobians.
2. Store or accumulate the lag-specific matrices.
3. Construct each horizon-specific matrix.
4. Compute its SVD.
5. Extract the top \(k\) right singular vectors.
6. Repeat using independent halves of the dataset.
7. Calculate pairwise subspace overlap between all horizons.
8. Repeat the analysis for the HMM and fact-retrieval datasets.

Use:

\[
k\in\{4,8,16\}
\]

where computationally feasible.

### Measurements

**A. Singular-value spectrum**

Plot:

\[
\sigma_1,\sigma_2,\ldots,\sigma_d
\]

for every horizon.

Investigate:

- Does the spectrum become more concentrated?
- Does the effective rank change?
- Does the leading singular value increase or decrease?
- Do dominant directions change?
- Are these changes consistent across random seeds?

**B. Subspace similarity**

Compare the leading \(k\)-dimensional right singular subspaces.

For two horizons \(H_1,H_2\):

\[
V_{H_1}^{(k)},V_{H_2}^{(k)}
\]

Compute principal angles:

\[
\cos\theta_i
=
\sigma_i
\left(
(V_{H_1}^{(k)})^T V_{H_2}^{(k)}
\right)
\]

Also report mean squared projection overlap:

\[
O(H_1,H_2)
=
\frac{1}{k}
\left\|
(V_{H_1}^{(k)})^T V_{H_2}^{(k)}
\right\|_F^2
\]

Values closer to one indicate stronger subspace overlap.

**C. Ground-truth alignment**

Compare the right singular vectors against the known HMM latent encoding directions.

If \(Q_i\) is an orthonormal basis for latent factor \(i\):

\[
A_i(H)
=
\frac{1}{k}
\left\|
(V_H^{(k)})^T Q_i
\right\|_F^2
\]

Compare against a random-subspace baseline.

**D. Retrieval performance**

For the fact retrieval task, examine whether horizon-dependent directions contain information about the correct answer.

Measure answer readout accuracy and the relationship between the source-fact representation and later query positions.

### What to look for

- A systematic change in singular-value concentration as \(H\) increases.
- Horizon-specific subspaces that differ beyond random sampling variation.
- Whether longer horizons favour representations associated with persistent information.
- Whether shorter horizons better capture local information.
- Whether the horizon effect differs between stationary and oscillatory HMM factors.
- Whether the results are stable across independent sequence samples.

### Interpretation

If the leading subspaces are almost identical across all horizons, the evidence for horizon-dependent representation selection is weak.

If they differ but show no alignment with ground-truth latent factors, we have evidence of mathematical sensitivity to horizon, but not yet evidence of meaningful representation discovery.

If longer horizons systematically align with persistent latent factors and shorter horizons with transient factors, that supports H1.

### Expected outputs

- Singular spectrum versus horizon.
- Subspace overlap heatmap.
- Ground-truth alignment versus horizon.
- Retrieval accuracy versus horizon.

## Experiment 2: Lag-Resolved Jacobian Analysis

**Priority: P0 — Mandatory**

Research question:

How does the influence of an intermediate representation evolve across future token positions?

Instead of aggregating over all lags immediately, retain:

\[
K_{\ell,0},K_{\ell,1},\ldots,K_{\ell,H-1}
\]

For each layer and latent factor, analyse how the downstream response changes across lags.

### What to run

1. Select a set of source positions.
2. Compute the Jacobian for every valid future target position.
3. Group the Jacobians by lag.
4. Average across sequences and source positions.
5. Calculate the magnitude and directional consistency of the resulting matrices.
6. Repeat for each known HMM latent factor.
7. Repeat for different persistence and velocity conditions.

### Measurements

1. Frobenius norm:

\[
M_\ell(\tau)=
\mathbb{E}_{x,t}
\left[
\|K_{\ell,\tau}(x,t)\|_F
\right]
\]

2. Spectral norm:

\[
S_\ell(\tau)=
\mathbb{E}_{x,t}
\left[
\|K_{\ell,\tau}(x,t)\|_2
\right]
\]

3. Directional response for ground-truth direction \(q_i\):

\[
r_i(\tau)
=
\mathbb{E}_{x,t}
\left[
\|K_{\ell,\tau}(x,t)q_i\|_2
\right]
\]

4. Signed or vector-valued response consistency:

\[
c_i(\tau)=
\frac{
\left\|
\mathbb{E}_{x,t}[K_{\ell,\tau}q_i]
\right\|_2
}{
\mathbb{E}_{x,t}
\left[
\|K_{\ell,\tau}q_i\|_2
\right]+\epsilon
}
\]

This last quantity measures whether the response is consistent across contexts rather than merely large in magnitude.

### Additional analysis

Calculate the lag autocorrelation of the directional response.

For a scalar directional projection:

\[
s_i(\tau)=q_i^T
\mathbb{E}_{x,t}[K_{\ell,\tau}]q_i
\]

Calculate:

\[
R_i(\Delta)=
\sum_\tau s_i(\tau)s_i(\tau+\Delta)
\]

This can help identify oscillatory patterns, although it should not replace the direct Fourier analysis.

### What to look for

- Does the magnitude decay with lag?
- Does the response change sign or direction?
- Are some latent factors more stable across lags than others?
- Does the response oscillate for nonzero-velocity latent factors?
- Does persistence correlate with response magnitude, response consistency, or both?
- Are magnitude and coherence telling different stories?

### Expected output

Plot response magnitude and directional consistency against lag.

This will tell us whether different latent directions have different propagation profiles.

## Experiment 3: Frequency Sweep / \(\omega\)-J-lens

**Priority: P0 — Central experiment**

Research question:

Can frequency-selective Jacobian lenses recover internal representations with different patterns of variation across token positions?

Construct:

\[
J_{\ell,H}(\omega)
\]

Suggested initial frequencies:

\[
\omega\in
\left\{
0,\frac{\pi}{8},\frac{\pi}{4},
\frac{\pi}{2},\frac{3\pi}{4},\pi
\right\}
\]

The exact frequency grid should also include frequencies matching the known HMM latent angular velocities.

### What to run

For every chosen layer and horizon:

1. Start with the stored lag-specific Jacobian matrices.
2. Apply the complex Fourier filter.
3. Construct the real and imaginary components.
4. Compute the SVD of the complex matrix where possible.
5. Extract the leading right singular subspaces.
6. Calculate alignment against each known latent factor.
7. Repeat using rectangular and Hann windows.
8. Compare with the zero-frequency lens.
9. Repeat with a random frequency assignment as a negative control.

Use the same input sequences for all frequencies.

### Measurements

For every frequency:

1. Singular-value spectrum.
2. Leading right singular vectors.
3. Leading left singular vectors.
4. Subspace similarity with other frequencies.
5. Ground-truth latent alignment.
6. Context-wise stability.

### Primary evaluation

For each latent factor \(i\), measure:

\[
A_i(\omega)
=
\frac{1}{k}
\left\|
V_\omega^{(k)*}Q_i
\right\|_F^2
\]

Prefer this full subspace-alignment metric for primary reporting.

A maximum-over-directions alignment metric can be included as a supplementary result.

### Important control

A frequency-selective matrix can have a different norm simply because of the filter.

Report:

- Raw singular values.
- Singular values after consistent normalization.
- Normalized singular-value distributions.
- Matrix Frobenius norm.
- Effective rank.

Do not confuse increased magnitude with improved representation selectivity.

### What to look for

The central expected pattern is:

- Stationary or slowly varying latent factors should be most visible at or near zero frequency.
- Oscillatory latent factors should show improved alignment at corresponding nonzero frequencies.
- Different frequencies should select measurably different right singular subspaces.
- The frequency of maximum alignment should correspond approximately to the known latent oscillation frequency.

This is a prediction, not a guaranteed result.

### Important interpretation

A peak in the frequency-alignment plot does not automatically establish that the model contains an explicit frequency-coded neuron or feature.

It establishes that the filtered Jacobian has a leading input subspace more aligned with the known latent representation at that frequency.

The causal experiment is needed to determine whether that direction has a meaningful downstream effect.

### Expected outputs

- Frequency versus latent alignment.
- Frequency versus singular spectrum.
- Frequency versus subspace similarity.
- Example recovered representations.

## Experiment 4: Persistence Sweep

**Priority: P0 — Mandatory**

Research question:

Does the persistence of information affect how strongly the J-lens identifies its representation?

Vary:

\[
\lambda\in\{0.70,0.85,0.95\}
\]

Keep angular velocity and other relevant parameters fixed.

### What to run

1. Generate separate HMM datasets for each persistence condition.
2. Train or load a corresponding transformer.
3. Verify task performance.
4. Compute the standard J-lens.
5. Compute horizon-dependent J-lenses.
6. Compute frequency-dependent J-lenses.
7. Measure latent alignment.
8. Measure singular-value concentration.
9. Measure lag-response magnitude and coherence.

Where possible, use matched architecture, training procedure, and sample counts across conditions.

### What to look for

- Does increasing persistence increase the response at larger lags?
- Does it increase directional consistency?
- Does it change the best-performing horizon?
- Does the zero-frequency lens become more aligned with highly persistent factors?
- Are these changes still present after controlling for overall Jacobian magnitude?

Expected result:

More persistent information may produce stronger long-range effects, but this is a hypothesis to test, not a guaranteed monotonic relationship.

A useful analysis is whether the measured Jacobian response magnitude and coherence explain the resulting singular-value ranking.

## Experiment 5: Angular Velocity / Lag-Coherence Sweep

**Priority: P0 — Mandatory**

Vary:

\[
v\in\{0,1,2,4\}
\]

with:

\[
\theta=\frac{2\pi v}{n}
\]

The underlying latent state will rotate at different rates across token positions.

### What to run

1. Generate separate datasets for each angular velocity.
2. Keep persistence fixed initially.
3. Train models under the same training configuration.
4. Verify that the models learn the prediction task.
5. Calculate lag-specific Jacobians.
6. Plot directional response against lag.
7. Apply frequency filters.
8. Calculate latent alignment for every frequency.
9. Compare the empirical peak frequency with the theoretical frequency.

### What to look for

- Does the lag-resolved response exhibit periodic structure?
- Does the periodicity change with angular velocity?
- Does zero-frequency averaging suppress alignment for rapidly oscillating factors?
- Does a matching nonzero-frequency lens recover that alignment?
- Does the empirical peak move in the expected direction as velocity changes?

The key question:

Can a nonzero-frequency J-lens identify a latent whose downstream influence oscillates across positions, even when ordinary zero-frequency averaging suppresses it?

This is one of the most interesting experiments in the project.

## Experiment 6: Context-Coherence Sweep

**Priority: P1**

Introduce context-dependent transformations of latent information.

For example:

A fact may be interpreted differently depending on an additional context key.

The model must condition its processing on this key.

### What to run

1. Create two or more context conditions.
2. Keep the underlying latent variables and task structure identical.
3. Introduce a controlled transformation of how latent information affects downstream predictions.
4. Train a model that must use the context key.
5. Compute Jacobians separately for each context.
6. Compute the globally averaged Jacobian.
7. Compare global and context-specific singular subspaces.
8. Evaluate context-specific and global lens alignment.

### Measurements

- Context-wise Jacobians.
- Average Jacobian.
- Within-context versus across-context alignment.
- Singular-vector stability.
- Performance of context-specific versus global lenses.

Define a simple consistency measure:

\[
\rho_c(v)=
\frac{
\|\mathbb{E}_c[G_cv]\|_2
}{
\mathbb{E}_c[\|G_cv\|_2]+\epsilon
}
\]

where \(G_c\) is the lag-aggregated Jacobian in context \(c\).

High values indicate consistent responses across contexts.

Low values indicate cancellation or context-specific effects.

### What to look for

- Does global averaging suppress directions that are strong within individual contexts?
- Do context-specific Jacobians recover directions that disappear under global averaging?
- Are nonzero-frequency lenses more or less robust to context changes?
- Does context-specific analysis improve latent alignment?
- Does context coherence explain the difference between global and context-specific singular spectra?

The purpose is to establish whether frequency filtering and context conditioning are complementary or competing ways of identifying representations.

## Experiment 7: Causal Intervention

**Priority: P0 — Mandatory if claiming mechanistic relevance**

This is the experiment that prevents the project from becoming merely a study of matrix decompositions.

Take a right singular vector:

\[
v_i
\]

from a particular horizon- or frequency-dependent J-lens.

Intervene on the intermediate activation:

\[
h'_{\ell,t}
=
h_{\ell,t}+\alpha v_i
\]

Then measure the change in downstream behaviour.

For synthetic tasks, measure:

- Next-token prediction.
- Latent-state prediction.
- Fact retrieval accuracy.
- Correct answer log-probability.

For example:

\[
\Delta_i(\alpha)
=
\log P(y^*\mid h+\alpha v_i)
-
\log P(y^*\mid h)
\]

where \(y^*\) is the correct answer.

### What to run

For each selected layer:

1. Extract the top right singular directions for each lens.
2. Select a held-out evaluation set.
3. Record baseline predictions.
4. Intervene at the source position.
5. Recompute the downstream forward pass.
6. Record changes in answer probabilities and task accuracy.
7. Repeat for positive and negative intervention strengths.
8. Compare against random and ground-truth directions.

Suggested intervention strengths:

\[
\alpha\in\{-2,-1,-0.5,0.5,1,2\}
\]

These are initial values in units of the activation-space direction norm. Also test smaller perturbations to examine the local linear regime.

### Compare interventions

1. Standard J-lens directions.
2. Short-horizon directions.
3. Long-horizon directions.
4. Frequency-specific directions.
5. Random unit directions.
6. Random directions matched by norm.
7. Ground-truth latent directions.

### Specificity tests

For the fact-retrieval task:

- Does steering a colour-related direction change colour answers more than entity-name answers?
- Does steering one entity's fact representation affect other entities?
- Does the intervention have different effects when the queried fact is relevant versus irrelevant?
- Does the intervention preserve unrelated predictions?

For the HMM:

- Does steering a latent direction alter the prediction associated with that latent?
- Does it leave independent latent predictions relatively unchanged?
- Does the effect depend on the query or observation context?

### Finite-difference validation

The Jacobian predicts:

\[
f(h+\alpha v)
\approx
f(h)+\alpha Jv
\]

Measure the actual nonlinear response and compare it with the first-order prediction.

Use multiple values of \(\alpha\).

Report where the linear approximation breaks down.

**Important:** A singular vector of the averaged Jacobian is not automatically a causally isolated feature. We need these interventions to establish whether the identified direction has a meaningful and selective effect.

## Experiment 8: Natural-Language Generalization

**Priority: P1**

Load Pythia-160M.

Use WikiText-103 validation text and a small sample of fact-retrieval prompts.

Compute:

- Standard J-lens.
- Horizon-dependent lenses.
- Frequency-dependent lenses.
- Singular-value spectra.
- Subspace overlaps.

### What to run

1. Load the pretrained checkpoint.
2. Select several layers distributed across the network.
3. Sample a fixed set of natural-language sequences.
4. Tokenize and record exact token positions.
5. Compute lag-specific Jacobians for valid source-target pairs.
6. Aggregate using the same horizon and frequency configurations as the synthetic experiment, subject to context-length limits.
7. Compare singular spectra and subspaces.
8. Run a small set of controlled counterfactual prompts.
9. Perform selected causal interventions.

### What to look for

- Does the singular spectrum change systematically across horizons?
- Are frequency-specific subspaces measurably different?
- Do different layers exhibit different horizon sensitivity?
- Are the results robust to changing the sampled text?
- Do controlled counterfactuals reveal differences in context sensitivity?
- Are the results qualitatively consistent with the synthetic experiments?

Since we do not know the exact ground-truth representations in Pythia, do not claim semantic identification based on visual inspection alone.

Use:

- Token-level probes.
- Controlled counterfactual prompts.
- Causal interventions.
- Context-wise stability.

The primary goal is replication of qualitative effects, not a definitive semantic interpretation.

---

# 6. Baselines and Ablations

Every primary experiment must have appropriate baselines.

## 6.1 Lens baselines

Implement:

1. Logit Lens.
2. Standard J-lens.
3. Horizon-specific J-lens.
4. Frequency-specific J-lens.
5. Random linear transport matrix with matched spectral norm.

If feasible, include Tuned Lens as an additional comparison, but it is not a prerequisite.

## 6.2 Aggregation baselines

Compare:

- Rectangular window.
- Hann window.
- Uniform averaging.
- Exponential lag weighting.

Exponential weighting:

\[
w_\tau=e^{-\beta\tau}
\]

This allows us to investigate whether simple recency weighting explains the observed effects.

## 6.3 Statistical baselines

Use:

- Random orthogonal subspaces.
- Random directions.
- Shuffled latent labels.
- Shuffled source-target pairings.
- Random frequency assignments.

These establish whether alignment is greater than chance.

## 6.4 Ablations

At minimum:

1. Different random seeds.
2. Different numbers of prompts.
3. Different sequence lengths.
4. Different transformer layers.
5. Different window sizes.
6. Different window functions.
7. Different frequencies.
8. Different latent persistence values.
9. Different angular velocities.
10. Different intervention magnitudes.

For every ablation, change one major variable at a time before testing combinations.

---

# 7. Evaluation Metrics

The following metrics should be implemented in `src/evaluation/metrics.py`.

## 7.1 Spectral concentration

Effective rank:

\[
r_{\mathrm{eff}}
=
\exp\left(
-\sum_i p_i\log p_i
\right)
\]

where:

\[
p_i=\frac{\sigma_i}{\sum_j\sigma_j}
\]

This measures how concentrated the singular spectrum is.

Also report stable rank:

\[
r_{\mathrm{stable}}
=
\frac{\|J\|_F^2}{\|J\|_2^2}
\]

These metrics are complementary.

## 7.2 Subspace overlap

Use principal angles and normalized Frobenius overlap.

This is the main metric for comparing different lenses.

## 7.3 Latent alignment

Measure projection onto the known ground-truth latent subspace.

Report:

- Alignment of individual leading directions.
- Alignment of top-k subspaces.
- Random-subspace baseline.
- Alignment confidence intervals.

## 7.4 Lag coherence

For a ground-truth direction \(v\):

\[
\rho_\tau(v)
=
\frac{
\left\|
\mathbb{E}_{c,\tau}[K(c,\tau)v]
\right\|_2
}{
\mathbb{E}_{c,\tau}
\left[
\|K(c,\tau)v\|_2
\right]+\epsilon
}
\]

This measures how consistently the downstream response points in the same direction across lags and contexts.

Be explicit about whether the expectation is over contexts, lags, or both.

## 7.5 Context coherence

\[
\rho_c(v)
=
\frac{
\|\mathbb{E}_c[G_cv]\|_2
}{
\mathbb{E}_c[\|G_cv\|_2]+\epsilon
}
\]

Use this to quantify whether a representation behaves similarly across contexts.

## 7.6 Causal metrics

Measure:

- Change in correct-answer log-probability.
- Change in task accuracy.
- Change in latent-state prediction.
- First-order prediction error.
- Specificity relative to unrelated outputs.

Report results over multiple intervention strengths.

## 7.7 Prediction error

For a finite intervention:

\[
E_{\mathrm{linear}}(\alpha)
=
\frac{
\|f(h+\alpha v)-f(h)-\alpha Jv\|_2
}{
\|\alpha Jv\|_2+\epsilon
}
\]

This tells us how reliable the first-order approximation is for the selected direction.

---

# 8. Statistical Analysis

We need to avoid making conclusions from one transformer, one seed, or a handful of prompts.

## 8.1 Sampling

Use the same prompts for every horizon and frequency condition.

This creates paired comparisons.

## 8.2 Bootstrap

Bootstrap over independent sequences or prompts.

Compute confidence intervals for:

- Latent alignment.
- Subspace overlap.
- Causal effects.
- Spectral concentration.

Do not treat individual token positions from the same sequence as independent observations.

## 8.3 Seed variation

Minimum:

- Three independent model seeds for a claim about training-run generalization.

For a hackathon, one seed can validate the pipeline, but results must be labelled preliminary.

## 8.4 Multiple comparisons

There will be multiple layers, horizons, frequencies, and latent factors.

Avoid interpreting every individually significant result as a discovery.

Use a suitable correction such as Benjamini-Hochberg when conducting multiple hypothesis tests.

## 8.5 Statistical reporting

For every main figure, report:

- Mean.
- Standard deviation or confidence interval.
- Number of independent sequences.
- Number of model seeds.
- Exact evaluation conditions.

---

# 9. Implementation Architecture

The repository should start clean and remain modular.

Suggested structure:

```text
temporal-jlens/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── hmm.yaml
│   ├── transformer.yaml
│   ├── horizons.yaml
│   └── frequencies.yaml
│
├── src/
│   ├── models/
│   │   ├── transformer.py
│   │   └── pretrained.py
│   │
│   ├── data/
│   │   ├── hmm_generator.py
│   │   ├── fact_retrieval.py
│   │   ├── babi_loader.py
│   │   └── text_loader.py
│   │
│   ├── training/
│   │   ├── train.py
│   │   └── evaluate.py
│   │
│   ├── jacobian/
│   │   ├── hooks.py
│   │   ├── lag_jacobian.py
│   │   ├── aggregation.py
│   │   ├── frequency_filter.py
│   │   └── validation.py
│   │
│   ├── lens/
│   │   ├── standard_jlens.py
│   │   ├── horizon_jlens.py
│   │   ├── omega_jlens.py
│   │   └── logit_lens.py
│   │
│   ├── interventions/
│   │   ├── steering.py
│   │   └── ablation.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── alignment.py
│   │   ├── subspace.py
│   │   ├── causal.py
│   │   └── statistics.py
│   │
│   ├── visualization/
│   │   ├── spectra.py
│   │   ├── heatmaps.py
│   │   └── propagation.py
│   │
│   └── utils/
│       ├── seed.py
│       ├── config.py
│       └── checkpoint.py
│
├── scripts/
│   ├── generate_data.py
│   ├── train_hmm.py
│   ├── fit_jlens.py
│   ├── run_horizon_sweep.py
│   ├── run_frequency_sweep.py
│   ├── run_interventions.py
│   └── run_pretrained.py
│
├── tests/
│   ├── test_jacobian.py
│   ├── test_causality.py
│   ├── test_frequency.py
│   └── test_metrics.py
│
├── notebooks/
│   └── analysis.ipynb
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── logs/
│
└── report/
    └── research_report.md
```

## 9.1 Recommended libraries

- PyTorch
- Transformers
- Datasets
- NumPy
- SciPy
- Matplotlib
- Seaborn
- PyYAML
- tqdm
- pytest

Optional:

- TransformerLens
- Weights & Biases
- Zarr or NumPy memory-mapped arrays

## 9.2 Jacobian computation

Avoid materializing a full Jacobian for every token, every layer, and every lag unless necessary.

A full Jacobian has shape:

\[
[d,d]
\]

per source-target pair.

For a sequence with \(T\) positions, \(L\) layers, and \(H\) lags, the computational cost can become significant.

Recommended approaches:

1. Use `torch.func.jacrev` or `torch.func.jacfwd` for small validation cases.
2. Use vector-Jacobian products when only a particular output projection is needed.
3. Use Jacobian-vector products when analysing directional responses.
4. Use batching or `vmap` where supported.
5. Cache lag-specific aggregates rather than storing every individual Jacobian.

For the full J-lens matrix, compute the relevant Jacobian blocks and accumulate them incrementally.

Use FP32 for Jacobian aggregation and SVD, even if the model forward pass uses a lower precision.

## 9.3 Mandatory correctness tests

Before running experiments:

**Test 1: Shape validation**

Verify all Jacobians have expected dimensions.

**Test 2: Causal masking**

For a causal transformer:

\[
\frac{\partial h_{L,t'}}
{\partial h_{\ell,t}}=0
\qquad \text{for }t'<t
\]

up to numerical tolerance.

**Test 3: Finite differences**

Compare:

\[
Jv
\]

against:

\[
\frac{f(h+\epsilon v)-f(h-\epsilon v)}{2\epsilon}
\]

for small \(\epsilon\).

**Test 4: Frequency zero**

Verify that:

\[
J_{\ell,H}(0)
\]

matches the standard zero-frequency aggregation.

**Test 5: Fourier consistency**

For a real lag sequence:

\[
J(-\omega)=\overline{J(\omega)}
\]

before any separate real/imaginary processing.

**Test 6: Reproducibility**

The same seed, checkpoint, dataset, and configuration should produce the same results within numerical tolerance.

---

# 10. Compute and Resource Management

The project should be designed around limited compute.

## 10.1 Minimum configuration

- One small transformer.
- One HMM dataset.
- Sequence length 192.
- Three representative layers.
- 100–500 sequences for initial Jacobian estimation.
- Horizons up to 64.
- A small frequency grid.

## 10.2 Recommended strategy

Start with a small subset of sequences.

Verify the complete pipeline.

Then increase the sample count until the estimated Jacobian and singular subspace become reasonably stable.

Use split-half analysis:

1. Divide sequences into two groups.
2. Fit Jacobians independently.
3. Compare leading singular subspaces.
4. Increase sample count if instability is substantial.

## 10.3 Caching

Cache:

- Model checkpoints.
- Tokenized datasets.
- Lag-specific Jacobian aggregates.
- Frequency-filtered matrices.
- SVD results.
- Experiment configurations.

Never recompute all Jacobians just to change a visualization.

## 10.4 Execution commands

The agent should expose experiments through reproducible command-line scripts.

Suggested interfaces:

```bash
# Generate the synthetic HMM dataset
python scripts/generate_data.py \
    --config configs/hmm.yaml

# Train the controlled transformer
python scripts/train_hmm.py \
    --config configs/transformer.yaml

# Validate Jacobian computation
pytest tests/test_jacobian.py -v

# Reproduce standard J-lens
python scripts/fit_jlens.py \
    --config configs/hmm.yaml \
    --mode standard

# Run horizon sweep
python scripts/run_horizon_sweep.py \
    --config configs/horizons.yaml

# Run frequency sweep
python scripts/run_frequency_sweep.py \
    --config configs/frequencies.yaml

# Run causal interventions
python scripts/run_interventions.py

# Run pretrained-model analysis
python scripts/run_pretrained.py
```

These are proposed interfaces; the agent should implement the argument parser and configuration loading accordingly.

Every command must save its configuration and outputs automatically.

---

# 11. Expected Figures

The final submission should include at least the following.

**Figure 1 — Experimental architecture**

A diagram showing source activation, lag-specific Jacobians, aggregation, and lens construction.

**Figure 2 — Horizon versus singular spectrum**

How singular values and effective rank change with \(H\).

**Figure 3 — Horizon subspace similarity**

A heatmap of pairwise subspace overlap across horizons.

**Figure 4 — Frequency versus latent alignment**

The most important frequency-sweep result.

**Figure 5 — Lag-resolved propagation**

Plots of response magnitude and coherence against token-position lag.

**Figure 6 — Persistence versus J-lens alignment**

How the identified latent directions change as persistence increases.

**Figure 7 — Angular velocity versus frequency preference**

Whether the frequency-specific lenses recover the expected latent oscillation patterns.

**Figure 8 — Causal intervention comparison**

Compare interventions using standard, short-horizon, long-horizon, and frequency-specific directions.

**Figure 9 — Pretrained model analysis**

If time permits, reproduce the most important qualitative effects on Pythia-160M.

For every figure, include:

- Clear axis labels.
- Units where applicable.
- Model and layer information.
- Dataset configuration.
- Number of samples.
- Error bars or confidence intervals where appropriate.
- A concise interpretation in the report.

---

# 12. Execution Phases and Completion Criteria

Work should proceed by experimental dependency, not by fixed timestamps.

## Phase 1: Infrastructure and model training

Tasks:

- Create repository.
- Set up environment.
- Implement HMM generator.
- Implement small transformer.
- Generate training data.
- Train the model.
- Verify validation accuracy.
- Compare against the HMM filtering baseline.

**Completion criteria:**

- Reproducible dataset generation.
- Saved model checkpoint.
- Validation and test metrics.
- Ground-truth latent arrays accessible.
- Model performance sufficient to justify representation analysis.

## Phase 2: Jacobian implementation

Tasks:

- Implement activation hooks.
- Implement lag-specific Jacobians.
- Validate with finite differences.
- Implement standard J-lens aggregation.
- Implement SVD.
- Plot singular spectrum.

**Completion criteria:**

- Correct Jacobian dimensions.
- Causal masking test passes.
- Finite-difference test passes.
- Standard J-lens matrix reproducible.
- Initial singular spectrum generated.

## Phase 3: Horizon experiments

Tasks:

- Implement horizon sweep.
- Compute subspace similarity.
- Compute latent alignment.
- Plot spectral changes.
- Perform split-half stability analysis.
- Compare different layers.

**Completion criteria:**

- All selected horizons evaluated.
- Subspace overlap heatmap generated.
- Latent alignment results generated.
- Sample stability assessed.
- Results and configurations saved.

## Phase 4: Frequency experiments

Tasks:

- Implement Fourier filtering.
- Validate zero-frequency equivalence.
- Compute real and imaginary components.
- Run frequency sweep.
- Compare with ground-truth angular velocities.
- Generate alignment plots.
- Run window-function controls.

**Completion criteria:**

- Frequency-filtered Jacobians computed.
- Zero-frequency validation passed.
- Frequency-alignment curves generated.
- Results compared against random-frequency controls.
- Spectral normalization documented.

## Phase 5: Causal validation

Tasks:

- Extract selected singular directions.
- Perform positive and negative interventions.
- Measure retrieval and next-token effects.
- Compare against random directions.
- Check first-order approximation errors.
- Measure intervention specificity.

**Completion criteria:**

- At least one horizon comparison.
- At least one frequency comparison.
- Random-direction baseline.
- Intervention dose-response curves.
- Linear approximation error analysis.

## Phase 6: Robustness and generalization

Tasks:

- Run additional seeds if feasible.
- Vary persistence.
- Vary angular velocity.
- Perform context-coherence analysis.
- Run pretrained Pythia analysis if compute permits.
- Evaluate sample-size sensitivity.

**Completion criteria:**

- Robustness results documented.
- Failed or unstable conditions identified.
- Generalization claims appropriately limited.

## Phase 7: Research report

Tasks:

- Consolidate results.
- Generate final figures.
- Write mathematical formulation.
- Document failures and negative results.
- Provide reproducible commands.
- Prepare hackathon presentation.

**Completion criteria:**

- Complete research report.
- Working repository.
- Reproducible experiments.
- Clear limitations.
- Explicit separation of reproduced and novel findings.

---

# 13. What Counts as Success?

The hackathon project is successful if it produces:

1. A correct implementation of lag-specific Jacobian computation.
2. A working standard J-lens baseline.
3. A horizon-dependent analysis.
4. A frequency-selective J-lens implementation.
5. At least one controlled experiment with known ground-truth latent representations.
6. A comparison of selected directions across horizons or frequencies.
7. At least one causal intervention experiment.
8. A short research report with reproducible results.

A particularly strong result would be:

- A latent with known oscillatory dynamics is poorly aligned with the standard zero-frequency J-lens.
- A nonzero-frequency lens improves its alignment.
- The selected direction predicts the corresponding downstream behaviour.
- The effect is statistically distinguishable from random directions.

This would provide an empirical demonstration of frequency-selective representation discovery.

A negative result is also useful if the implementation and controls are sound.

## 13.1 Decision criteria for the central hypotheses

The agent should explicitly evaluate the following.

| Hypothesis | Evidence supporting it | Evidence against it |
|---|---|---|
| H1: Horizon dependence | Distinct stable subspaces and systematic changes in latent alignment | Similar subspaces and alignment across horizons |
| H2: Frequency selectivity | Peak alignment at frequencies matching known latent dynamics | No systematic relationship between latent dynamics and peak frequency |
| H3: Ground-truth alignment | Alignment exceeds random-subspace controls | Alignment is indistinguishable from chance |
| H4: Causal relevance | Selected directions produce predicted and selective behavioural effects | Directions have weak, nonspecific, or inconsistent effects |
| H5: Generalization | Qualitative effects appear in Pythia | Effects are absent or substantially different in natural-language settings |

Do not define success as obtaining the expected result.

Define success as obtaining a technically correct, controlled, and interpretable result.

---

# 14. Risks and Common Failure Modes

## 14.1 Confusing horizon and frequency

Changing \(H\) does not automatically isolate a temporal frequency.

A larger averaging window can suppress oscillatory responses, but it also changes the sample aggregation and variance.

Always analyse horizon and frequency separately.

## 14.2 Misinterpreting singular vectors

A singular vector of an averaged Jacobian is not necessarily a neuron, SAE feature, or independent semantic concept.

It is a direction of the linear operator defined by the aggregation.

Interpret it accordingly.

## 14.3 Incorrect causal interpretation

A high singular value does not imply that the corresponding direction controls a particular semantic behaviour.

Interventions and specificity controls are necessary.

## 14.4 Model not learning the task

If the transformer does not approach the Bayes-optimal predictor, the representation analysis becomes difficult to interpret.

Validate task performance before proceeding.

## 14.5 Insufficient Jacobian samples

Averaging over too few sequences can create unstable singular directions.

Use split-half analysis and report uncertainty.

## 14.6 Frequency artefacts

Frequency filters may produce large changes in singular values because of normalization, windowing, or boundary effects.

Compare normalized spectra, matched window functions, and random controls.

## 14.7 Overclaiming novelty

The theoretical basis for \(\omega\)-J-lenses is already published as a preprint.

Our work should clearly distinguish replication, extension, and new empirical findings.

## 14.8 Confusing token distance with memory duration

A Jacobian between positions separated by 64 tokens measures downstream differential influence across that positional separation.

It does not prove that the model explicitly stores a fact for 64 tokens.

A representation can be regenerated, transformed, or reconstructed at later positions.

Use controlled retrieval tasks and interventions before making memory-related claims.

## 14.9 Confusing a Fourier peak with an internal oscillatory neuron

A frequency peak in an aggregated Jacobian indicates a frequency-dependent pattern in the downstream response.

It does not establish that an individual neuron oscillates.

The analysis concerns residual-space transformations, not necessarily single-neuron activity.

---

# 15. Final Deliverables

The repository must contain:

- [ ] Working HMM data generator.
- [ ] Controlled fact-retrieval generator.
- [ ] Trained transformer checkpoint.
- [ ] Standard J-lens implementation.
- [ ] Lag-specific Jacobian implementation.
- [ ] Horizon-dependent J-lens implementation.
- [ ] Frequency-dependent J-lens implementation.
- [ ] SVD and subspace analysis.
- [ ] Ground-truth latent alignment evaluation.
- [ ] Causal intervention implementation.
- [ ] Finite-difference validation.
- [ ] Experiment configuration files.
- [ ] Reproducible experiment scripts.
- [ ] At least six useful research figures.
- [ ] Research report.
- [ ] README with exact reproduction commands.

---

# 16. Research References

The agent must read these before implementing the mathematical core.

### Primary papers

1. **Ostrow et al. (2026)** — [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955)

   Essential. Introduces the mathematical theory of magnitude, lag coherence, context coherence, and \(\omega\)-J-lenses.

2. **Gurnee et al. (2026)** — [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/)

   Original Jacobian Lens and J-space work. Read the mathematical formulation and experimental methodology.

3. **Belrose et al. (2023)** — [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112)

   Useful for understanding the distinction between ordinary logit lenses, learned lenses, and Jacobian-based transport.

4. **Biderman et al. (2023)** — [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373)

   Relevant for the pretrained model experiments.

### Code references

- [Official Anthropic Jacobian Lens repository](https://github.com/anthropics/jacobian-lens)
- [Minimal J-lens implementation](https://github.com/idhantgulati/j-lens)
- [EleutherAI Pythia repository](https://github.com/EleutherAI/pythia)

The official Anthropic implementation should be the primary reference for reproducing the standard lens. Do not blindly copy a third-party implementation without checking its mathematical conventions.

---

# 17. Instructions to the Implementing Agent

Work from an empty repository.

Prioritize correctness and reproducibility over feature completeness.

Follow this order:

1. Read the original J-lens paper and the mathematical theory paper.
2. Inspect the official Anthropic implementation.
3. Write down the exact tensor shapes and averaging conventions before coding.
4. Build the HMM dataset.
5. Train and validate the small transformer.
6. Implement and validate lag-specific Jacobians.
7. Reproduce standard J-lens.
8. Implement horizon-dependent aggregation.
9. Implement frequency-selective aggregation.
10. Run the controlled latent-alignment experiments.
11. Run causal interventions.
12. Perform robustness analysis.
13. Write the report.

**Do not proceed to the next major experiment if the preceding experiment fails its correctness checks.**

Do not fabricate results, silently change mathematical definitions, or report an experiment as completed merely because its script executes.

For every experiment, save:

- Configuration.
- Random seed.
- Dataset identifier.
- Model checkpoint.
- Metrics.
- Figures.
- Logs.

If an experiment cannot be completed within the hackathon, document the implementation status and the exact remaining work.

The final research report must distinguish clearly between:

- Established theoretical results.
- Previously published empirical results.
- Results independently reproduced.
- New experimental findings.
- Hypotheses that remain untested.

**The ultimate goal is not to produce a new visualization of J-lens. It is to understand, quantitatively and causally, which information-propagation structures different Jacobian aggregations reveal and which structures they suppress.**