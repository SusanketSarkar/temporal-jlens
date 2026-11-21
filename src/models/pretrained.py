"""Wrapper for pretrained GPTNeoX (Pythia-160M) exposing the same
forward_prefix / forward_suffix interface used by the small controlled
transformer, so the lag-Jacobian and lens machinery can be reused (Exp 8)."""

from __future__ import annotations

import torch


class PythiaModel:
    def __init__(self, name: str = "EleutherAI/pythia-160m",
                 device: str = "cpu", dtype=torch.float32,
                 attn_implementation: str = "eager"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        # Eager attention keeps the forward/backward pass fully explicit and
        # differentiable, which matters for clean Jacobians (SDPA can introduce
        # non-smoothness / less accurate autograd in some versions).
        self.m = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dtype, attn_implementation=attn_implementation).to(device)
        self.m.eval()
        self.d = int(self.m.config.hidden_size)
        self.L = int(self.m.config.num_hidden_layers)
        self.device = device

    def d_model(self):
        return self.d

    def eval(self):
        self.m.eval()
        return self

    def train(self, mode=True):
        self.m.train(mode)
        return self

    def _pos_ids(self, T: int):
        return torch.arange(T).unsqueeze(0).to(self.device)

    def _attn_mask(self, T: int):
        # Return None so each GPTNeoX layer applies its own full causal mask
        # (the 4.46.x SDPA path expects attention_mask to be None or 4D, and we
        # bypass the top-level model's 2D->4D conversion by calling layers
        # directly). Sequences passed to this adapter must therefore be
        # unpadded; pad only in a way that keeps every row full-length.
        return None

    def _pos_emb(self, h: torch.Tensor, T: int):
        pos = torch.arange(T).unsqueeze(0).to(h.device)
        return self.m.gpt_neox.rotary_emb(h, position_ids=pos), self._attn_mask(T)

    def forward_prefix(self, ell: int, x: torch.Tensor) -> torch.Tensor:
        """Residual stream after layer ell (index ell), for input token ids x."""
        body = self.m.gpt_neox
        h = body.embed_in(x)
        pos_emb, mask = self._pos_emb(h, x.shape[1])
        for i in range(ell + 1):
            h = body.layers[i](h, mask, position_embeddings=pos_emb)[0]
        return h

    def forward_suffix(self, ell: int, h: torch.Tensor) -> torch.Tensor:
        """Continue from the layer-ell residual h through the remaining layers +
        final norm -> final residual stream."""
        body = self.m.gpt_neox
        pos_emb, mask = self._pos_emb(h, h.shape[1])
        for i in range(ell + 1, self.L):
            h = body.layers[i](h, mask, position_embeddings=pos_emb)[0]
        return body.final_layer_norm(h)

    def logits(self, h_L: torch.Tensor) -> torch.Tensor:
        return self.m.embed_out(h_L)


if __name__ == "__main__":
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = PythiaModel(device=str(dev))
    x = p.tok("The quick brown fox jumps over the lazy dog and then ran away.",
              return_tensors="pt").to(dev)
    ell, t = 3, 4
    base = p.forward_prefix(ell, x["input_ids"]).detach()
    print("prefix shape:", tuple(base.shape))
    hL = p.forward_suffix(ell, base)
    print("final shape:", tuple(hL.shape))

    def f(h):
        return p.forward_suffix(ell, h)[0, t, :]

    J = torch.func.jacrev(f)(base)[:, 0, t, :].detach().cpu().numpy()
    import numpy as np
    j = 5
    eps = 1e-2
    # central difference along column j
    d = torch.zeros_like(base); d[0, t, j] = eps
    with torch.no_grad():
        fd = ((f(base + d) - f(base - d)) / (2 * eps)).detach().cpu().numpy()
    rel = np.linalg.norm(J[:, j] - fd) / (np.linalg.norm(fd) + 1e-8)
    print("J shape", J.shape, "finite", bool(np.isfinite(J).all()),
          "FD rel err (col %d) = %.2e" % (j, rel))
