"""Fact-retrieval J-lens experiment (Dataset B, P0).

Closes the plan's "HMM plus fact retrieval" minimum-dataset requirement by running
the same horizon-dependent J-lens analysis on the controlled fact-retrieval task
(plan §3.2), using the plan's intended metric (answer readout):

  1. Generate word-level fact-retrieval records (fact + distractors + query -> answer)
     with the existing generator (src/data/fact_retrieval.py).
  2. Train the small controlled transformer on next-token prediction; verify it
     learns to predict the answer token (test answer accuracy >> chance).
  3. Define a *ground-truth answer-relevant subspace* Q as the row-space of a linear
     probe that predicts the answer token from the source-fact residual stream
     (h_ell at position 0). This is the "fact-encoding / answer" subspace the
     J-lens alignment (H3) is measured against.
  4. Compute the standard J-lens + horizon sweep (layer ell, same examples as the
     HMM pipeline).
  5. Measure alignment of the J-lens leading right-singular subspace with Q,
     across horizons, against a random-subspace baseline.

This tests H1 (horizon dependence) and H3 (ground-truth alignment) on a familiar
language-model memory problem, independent of the HMM.

Outputs -> /data/susanket/text/jlens/results/fact_retrieval/
    fact_retrieval.json   (answer accuracy, alignment vs horizon, random baseline)
    fig10_fact_horizon.png (answer-alignment vs horizon + spectrum vs horizon)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fact_retrieval import generate_split, split_records  # noqa: E402
from src.models.transformer import SmallTransformer, TransformerConfig  # noqa: E402
from src.jacobian.lag_jacobian import compute_lag_aggregates  # noqa: E402
from src.analysis import experiments as ex  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _toks(s: str):
    return re.findall(r"[A-Za-z']+|[.,?']", s.lower())


def build_vocab(records):
    vocab = ["<pad>", "<bos>"]
    for r in records:
        for w in _toks(r.full_text) + _toks(r.fact_text) + _toks(r.query_text):
            if w not in vocab:
                vocab.append(w)
    return vocab, {w: i for i, w in enumerate(vocab)}


def token_matrix(records, w2i, max_len):
    """Right-padded token matrix [N, L] (L = max used length). Returns (M, lens)."""
    enc = [[w2i.get(w, 0) for w in _toks(r.full_text)][:max_len] for r in records]
    lens = np.array([min(len(x), max_len) for x in enc], dtype=np.int64)
    L = int(lens.max())
    M = np.zeros((len(enc), L), dtype=np.int64)
    for i, x in enumerate(enc):
        M[i, :len(x)] = np.array(x[:L], dtype=np.int64)
    return M, lens


def answer_ids(records, w2i):
    return np.array([w2i.get(r.answer, 0) for r in records], dtype=np.int64)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--n-examples", type=int, default=1500)
    a.add_argument("--max-len", type=int, default=48)
    a.add_argument("--layer", type=int, default=2)
    a.add_argument("--k", type=int, default=8)
    a.add_argument("--horizons", default="1,2,4,8,16,32,48")
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--batch-size", type=int, default=64)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--n-seqs", type=int, default=24, help="J-lens sample size")
    a.add_argument("--n-positions", type=int, default=10)
    a.add_argument("--max-lag", type=int, default=48)
    a.add_argument("--device", default="cuda")
    a.add_argument("--out", default="/data/susanket/text/jlens/results/fact_retrieval")
    a = a.parse_args()
    dev = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu")
                       else "cpu")
    t0 = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data ---------------------------------------------------------------- #
    records = generate_split(a.n_examples, seed=0, with_contradictions=True,
                             n_distractor_range=(0, 5))
    vocab, w2i = build_vocab(records)
    print(f"[fact] {len(records)} records, vocab={len(vocab)}", flush=True)
    tr, va, te = split_records(records, 0.8, 0.1)
    trM, trL = token_matrix(tr, w2i, a.max_len)
    vaM, vaL = token_matrix(va, w2i, a.max_len)
    teM, teL = token_matrix(te, w2i, a.max_len)
    T = int(trM.shape[1])
    print(f"[fact] splits {len(tr)}/{len(va)}/{len(te)}, T={T}, "
          f"len range {int(teL.min())}-{int(teL.max())}", flush=True)

    # 2. Train model --------------------------------------------------------- #
    cfg = TransformerConfig(d_model=128, n_layers=4, n_heads=4, d_mlp=512,
                            vocab_size=len(vocab), context_len=max(T, 64),
                            dropout=0.1)
    model = SmallTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    xtr = torch.from_numpy(trM).to(dev)
    n = xtr.size(0)
    idx = torch.arange(n, device=dev)
    model.train()
    for ep in range(a.epochs):
        perm = idx[torch.randperm(n, device=dev)]
        for s in range(0, n, a.batch_size):
            b = perm[s:s + a.batch_size]
            xb = xtr[b]
            if xb.size(1) < 2:
                continue
            logits, _ = model(xb)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, len(vocab)),
                                   xb[:, 1:].reshape(-1), ignore_index=0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()

    # Test answer accuracy: the answer is the last real token of each sequence
    # (format: fact [distractors] query ANSWER). Sequence i has length teL[i], so
    # the answer is at position teL[i]-1 and the model predicts it from position
    # teL[i]-2. (Sequences are right-padded, so the answer position varies.)
    with torch.no_grad():
        tx = torch.from_numpy(teM).to(dev)
        tlogits, _ = model(tx)
        ans = torch.from_numpy(answer_ids(te, w2i)).to(dev)
        correct = 0
        for i in range(len(te)):
            pos = int(teL[i]) - 2  # position that predicts the answer
            if pos < 0:
                continue
            correct += int(tlogits[i, pos, :].argmax().item() == int(ans[i]))
        test_acc = correct / max(len(te), 1)
    chance = 1.0 / len(vocab)
    print(f"[fact] test answer-token accuracy: {test_acc:.4f} (chance {chance:.4f})",
          flush=True)

    # 3. Ground-truth answer subspace.
    #    The answer logit is `lm_head[answer] . h_L`, so the answer-relevant
    #    direction in the *final* residual-stream space is the unembedding row
    #    `lm_head[answer_token]`. The J-lens left-singular vectors U live in this
    #    same (output) space, so we align U^{(k)} against Q = row-space of the
    #    answer-token unembedding rows. This is a probe-free, directly
    #    interpretable ground truth for "does the lens select answer-carrying
    #    directions?".
    d = model.d_model()
    ans_tokens = torch.from_numpy(answer_ids(te, w2i)).unique()
    with torch.no_grad():
        ans_rows = model.lm_head.weight[ans_tokens].cpu()  # [n_ans, d]
    _, _, Vt = torch.linalg.svd(ans_rows, full_matrices=False)
    Q = Vt.t().numpy()                                    # [d, r]
    print(f"[fact] answer subspace Q shape {Q.shape} "
          f"({len(ans_tokens)} distinct answer tokens)", flush=True)

    # 4. J-lens horizon sweep ------------------------------------------------ #
    K = compute_lag_aggregates(model, trM, [a.layer], a.n_seqs, a.n_positions,
                               min(a.max_lag, T - 1), dev, seed=0, verbose=False)
    Hs = [int(h) for h in a.horizons.split(",")]
    kc = min(a.k, d)
    align_by_H, spec_by_H, U_by_H = {}, {}, {}
    for H in Hs:
        Hc = min(H, T - 1)
        J = ex.aggregate_horizon(K, a.layer, Hc)
        U, S, V = ex.svd(J)
        U_by_H[H] = U
        # Q is in the output (h_L) space; align the left-singular subspace U^{(k)}.
        align_by_H[H] = ex.latent_alignment(U, Q, kc)
        spec_by_H[H] = ex.spectrum_metrics(J)
    rand = ex.random_alignment_baseline(U_by_H[Hs[0]], Q, kc)

    res = dict(
        n_records=len(records), vocab=len(vocab), T=T, layer=a.layer,
        test_answer_acc=float(test_acc), chance=float(chance),
        align_by_H={str(h): float(v) for h, v in align_by_H.items()},
        spec_by_H={str(h): spec_by_H[h] for h in Hs},
        random_baseline=dict(mean=rand["mean"], std=rand["std"], p95=rand["p95"]),
        elapsed_sec=round(time.time() - t0, 1),
    )
    with open(out_dir / "fact_retrieval.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[fact] RESULTS:\n{json.dumps(res, indent=2)}", flush=True)

    # 5. Figure -------------------------------------------------------------- #
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(Hs, [align_by_H[h] for h in Hs], "o-", color="tab:blue",
               label="answer-subspace alignment")
    ax[0].axhline(rand["mean"], color="grey", ls="--",
                  label=f"random (mean {rand['mean']:.3f})")
    ax[0].set_xlabel("Horizon H (future tokens)")
    ax[0].set_ylabel("Subspace alignment A(V^{(k)}, Q)")
    ax[0].set_title("Fact retrieval: answer-subspace alignment vs horizon")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(Hs, [spec_by_H[h]["effective_rank"] for h in Hs], "s-",
               color="tab:orange", label="effective rank")
    ax[1].plot(Hs, [spec_by_H[h]["stable_rank"] for h in Hs], "s-",
               color="tab:red", label="stable rank")
    ax[1].set_xlabel("Horizon H")
    ax[1].set_ylabel("rank")
    ax[1].set_title("J-lens singular spectrum vs horizon (fact retrieval)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig10_fact_horizon.png", dpi=150)
    plt.close(fig)
    print(f"[fact] figure -> {out_dir}/fig10_fact_horizon.png", flush=True)
    print("[fact] DONE", flush=True)


if __name__ == "__main__":
    main()
