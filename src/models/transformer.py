"""Small decoder-only Transformer with clean prefix/suffix forward passes.

The residual stream is defined as:
    h_0 = embed(x)                       (before block 0)
    h_k = block_{k-1}(h_{k-1})          (after block k-1)
    h_L = block_{L-1}(h_{L-1})          (after the last block, BEFORE final norm)

`h_L` (before final norm / unembedding) is the Jacobian target used throughout.

The model exposes:
- forward_prefix(ell, x):  h_ell for ell in [0, L]
- forward_suffix(ell, h):  h_L from a residual stream h at layer ell
- forward(x):              full logits + final residual stream

Pre-norm (RMSNorm) blocks with RoPE attention and a position-independent MLP.
No dropout (determinism is required for Jacobian analysis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_mlp: int = 512
    vocab_size: int = 81
    context_len: int = 192
    rope_base: float = 10000.0
    tie_weights: bool = False
    dropout: float = 0.0  # training-time only; off in eval mode (determinism)

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., dim]
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope_freqs(d_head: int, max_len: int, base: float,
                          device: torch.device) -> torch.Tensor:
    """Return inverse frequencies of shape [d_head // 2]."""
    inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    return inv_freq  # [d_head//2]


def apply_rope(x: torch.Tensor, inv_freq: torch.Tensor,
               positions: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings.

    x: [B, n_heads, T, d_head]
    positions: [T] (integer positions)
    """
    B, H, T, D = x.shape
    half = D // 2
    # angles: [T, half]
    freqs = torch.outer(positions.float(), inv_freq)  # [T, half]
    cos = freqs.cos()  # [T, half]
    sin = freqs.sin()  # [T, half]
    # x: split into first-half and second-half of dims
    x1 = x[..., :half]   # [B, H, T, half]
    x2 = x[..., half:]   # [B, H, T, half]
    cos = cos[None, None, :, :]  # [1, 1, T, half]
    sin = sin[None, None, :, :]
    # rotate: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1)  # [B, H, T, D]


class Attention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.d_model = cfg.d_model
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        B, T, _ = x.shape
        qkv = self.qkv(x)  # [B, T, 3*d_model]
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, T, d_model]
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        positions = torch.arange(T, device=x.device)
        q = apply_rope(q, inv_freq, positions)
        k = apply_rope(k, inv_freq, positions)
        # Causal attention.
        scale = math.sqrt(self.d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B, H, T, T]
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # [B, H, T, D]
        out = out.transpose(1, 2).reshape(B, T, self.d_model)  # [B, T, d_model]
        return self.out_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.fc2 = nn.Linear(cfg.d_mlp, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.dropout = cfg.dropout
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        if self.dropout > 0:
            x = x + F.dropout(self.attn(self.attn_norm(x), inv_freq),
                              p=self.dropout, training=self.training)
            x = x + F.dropout(self.mlp(self.mlp_norm(x)),
                              p=self.dropout, training=self.training)
        else:
            x = x + self.attn(self.attn_norm(x), inv_freq)
            x = x + self.mlp(self.mlp_norm(x))
        return x


class SmallTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.embedding.weight
        # Precompute RoPE frequencies lazily on first forward (device-dependent).
        self._inv_freq = None

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        if self._inv_freq is None or self._inv_freq.device != device:
            self._inv_freq = precompute_rope_freqs(
                self.cfg.d_head, self.cfg.context_len, self.cfg.rope_base, device)
        return self._inv_freq

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.attn.qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.mlp.fc1.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=0.02)
        if not self.cfg.tie_weights:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        # RMSNorm weights remain 1 (as initialized in RMSNorm).

    # ---- residual-stream access ------------------------------------------
    def forward_prefix(self, ell: int, x: torch.Tensor) -> torch.Tensor:
        """Return h_ell (residual stream after `ell` blocks). x: [B, T] token ids."""
        if not (0 <= ell <= self.cfg.n_layers):
            raise ValueError(f"ell={ell} out of range [0, {self.cfg.n_layers}]")
        inv_freq = self._get_inv_freq(x.device)
        h = self.embedding(x)  # h_0
        for i in range(ell):
            h = self.blocks[i](h, inv_freq)
        return h

    def forward_suffix(self, ell: int, h: torch.Tensor) -> torch.Tensor:
        """Continue from residual stream h at layer ell to h_L. h: [B, T, d]."""
        if not (0 <= ell <= self.cfg.n_layers):
            raise ValueError(f"ell={ell} out of range [0, {self.cfg.n_layers}]")
        inv_freq = self._get_inv_freq(h.device)
        for i in range(ell, self.cfg.n_layers):
            h = self.blocks[i](h, inv_freq)
        return h

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B,T,V], h_L [B,T,d])."""
        h_L = self.forward_suffix(0, self.forward_prefix(0, x))
        logits = self.lm_head(self.final_norm(h_L))
        return logits, h_L

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        """Map a residual-stream vector to logits (final norm + unembedding)."""
        return self.lm_head(self.final_norm(h))

    def n_layers(self) -> int:
        return self.cfg.n_layers

    def d_model(self) -> int:
        return self.cfg.d_model
