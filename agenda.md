The basic idea is that the **Jacobian Lens tells us which directions in a model's residual stream have the strongest influence on its downstream computation.** But we wanted to ask a slightly different question: does the answer change depending on *when* we look at that downstream influence?

Imagine perturbing a representation at token \(t\), then measuring its effect 1, 2, 4, 8, or 16 tokens later. That's the **temporal horizon**. Instead of simply averaging all these effects, we can also combine them in a way that looks for a particular rhythm or frequency. That's the **frequency-dependent J-lens**.

We tested this in a small Transformer trained on synthetic sequences containing two kinds of hidden information:
- A stationary factor, which tends to stay the same.
- An oscillating factor, which rotates through states at a known rate.

And here's what we found:

1. **The time horizon matters.** Changing how far into the future we measure influence changes which internal directions the J-lens identifies. The stationary factor aligns particularly well at an intermediate horizon (8 tokens). So the aggregation window isn't just a technical setting; it affects what representations we see.

2. **The frequency result is particularly interesting.** The frequency-filtered J-lens actually recovered the known rhythms of the hidden factors. The stationary factor peaked at frequency 0, while the oscillating factor peaked at \(\pi/2\), exactly where its known rotation rate predicts. In simple terms, if information changes at a particular rhythm, we can use a J-lens tuned to that rhythm to make its representation more visible.

3. **These directions actually matter.** We perturbed the model along the directions identified by the J-lens and measured what happened downstream. Its leading direction produced a larger behavioural effect than the ground-truth directions or random directions. However, it wasn't specific to one factor: it influenced both hidden factors, suggesting that it captures a high-impact mixture rather than a clean, isolated feature.

So the broad takeaway is: **the J-lens doesn't necessarily reveal one fixed set of important representations. What it reveals depends on the timescale and frequency of downstream information propagation.** A representation that looks unimportant when you average everything together might become visible when you look at the right temporal frequency.

One important caveat: so far, these results come from a controlled synthetic Transformer. We haven't yet established that the same effects hold in pretrained LLMs; our Pythia experiment is still blocked by an implementation issue.

More detailed:
The key idea is **averaging can cancel out a signal, even when that signal is strong at every individual time step.**

Imagine a representation whose downstream influence oscillates over time. For simplicity, suppose its influence on a particular direction looks like this:

**Example: influence across successive token positions**

Illustrative values, not measured experimental data.

1

2

3

4

5

6

7

8

Positive influence

Negative influence

**Average influence = 0**

The signal is present, but positive and negative contributions cancel.

If you use the standard J-lens, which averages influence across future token positions, these alternating effects can cancel each other. The resulting Jacobian may show very little influence in that direction.

But now imagine asking a different question:

*What if I only want to measure influence that varies at a particular frequency?*

That's what frequency means here. It describes **how quickly the downstream influence changes as we move across token positions**.

- Frequency 0: influence stays roughly constant across positions.
- Low non-zero frequency: influence changes slowly.
- Higher frequency: influence oscillates more rapidly.

The frequency-dependent J-lens uses a Fourier weighting to distinguish these patterns instead of treating every time position identically.

\\[ J(\omega)=\frac{1}{H}\sum\_{\tau=0}^{H-1}e^{-i\omega\tau}K\_\tau \\]

You don't need to worry about the complex exponential yet. Intuitively, it lets us ask: *which directions in the residual stream have downstream effects that follow this particular rhythm?*

**What did our experiment show?**

We trained a Transformer on synthetic data with two hidden factors:

- One stationary factor, which doesn't rotate through states. Its strongest alignment was at frequency \\(0\\).
- One oscillating factor, which rotates through states at a known rate. Its strongest alignment was at frequency \\(\pi/2\\), exactly the predicted frequency.

So we could recover the hidden oscillation rate by looking at which frequency-filtered J-lens aligned most strongly with its representation.

**The important distinction:** we're not claiming that individual neurons are oscillating, or that the model literally stores a frequency label. We're saying that the *effect of perturbing an internal representation on downstream computation* can vary rhythmically across token positions, and frequency filtering helps isolate those patterns.

That's the intuition behind the result.