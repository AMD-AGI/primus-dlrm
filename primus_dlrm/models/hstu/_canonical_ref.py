"""Canonical HSTU layer math expressed in long form, for unit-test use.

This is intentionally written differently from ``stu.py`` (loop-based, no
einsum, explicit slicing) so a coding mistake in one wouldn't mask the same
mistake in the other. Used only by ``tests/test_hstu_layer_equivalence.py``.

Math reproduced from the published HSTU paper + the publicly described
reference math in upstream's pure-PyTorch hstu attention. No upstream code
is vendored.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class STULayerRef(nn.Module):
    """Reference implementation of one STULayer.

    Same parameters as ``primus_dlrm.models.hstu.STULayer`` (so weights can be
    copied between the two and outputs compared), but the math is expressed
    via loops and explicit slicing instead of fused einsum.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        attention_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        layer_norm_eps: float = 1.0e-6,
    ):
        super().__init__()
        self.d_model = d_model
        self.H = num_heads
        self.Da = attention_dim
        self.Dv = hidden_dim
        self.dropout_p = dropout

        proj_out = (2 * hidden_dim + 2 * attention_dim) * num_heads
        self._uvqk = nn.Linear(d_model, proj_out, bias=True)
        self._o = nn.Linear(hidden_dim * num_heads, d_model, bias=True)
        self._norm_input = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self._norm_attn = nn.LayerNorm(hidden_dim * num_heads, eps=layer_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        relative_bias: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, Da, Dv = self.H, self.Da, self.Dv

        normed = self._norm_input(x)
        uvqk = F.silu(self._uvqk(normed))
        U = uvqk[..., : H * Dv]
        V = uvqk[..., H * Dv : 2 * H * Dv]
        Q = uvqk[..., 2 * H * Dv : 2 * H * Dv + H * Da]
        K = uvqk[..., 2 * H * Dv + H * Da :]

        Q_r = Q.view(B, N, H, Da)
        K_r = K.view(B, N, H, Da)
        V_r = V.view(B, N, H, Dv)

        # Per-head scores via explicit head loop.
        out_heads = []
        for h in range(H):
            Qh = Q_r[:, :, h, :]  # [B, N, Da]
            Kh = K_r[:, :, h, :]
            Vh = V_r[:, :, h, :]  # [B, N, Dv]
            # scores[b, n, m] = sum_d Qh[b,n,d] * Kh[b,m,d]
            scores = torch.matmul(Qh, Kh.transpose(-2, -1))  # [B, N, N]
            if relative_bias is not None:
                scores = scores + relative_bias
            attn = F.silu(scores) / float(N)

            pair_valid = valid_mask.unsqueeze(-1) & valid_mask.unsqueeze(-2)
            if causal:
                cmask = torch.ones(N, N, dtype=torch.bool, device=x.device).tril()
                pair_valid = pair_valid & cmask
            attn = attn * pair_valid.to(attn.dtype)

            # head_out[b, n, dv] = sum_m attn[b,n,m] * Vh[b,m,dv]
            head_out = torch.matmul(attn, Vh)  # [B, N, Dv]
            out_heads.append(head_out)

        out = torch.cat(out_heads, dim=-1)  # [B, N, H*Dv]
        out = self._norm_attn(out) * U
        if self.dropout_p > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout_p, training=True)
        out = self._o(out)
        return out + x


class RelativeBiasRef(nn.Module):
    """Reference for ``RelativeBucketedTimeAndPositionBasedBias``."""

    def __init__(self, max_seq_len: int, num_buckets: int = 128):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.num_buckets = num_buckets
        self._ts_w = nn.Parameter(torch.zeros(num_buckets + 1))
        self._pos_w = nn.Parameter(torch.zeros(2 * max_seq_len - 1))

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        B, N = timestamps.shape
        out = timestamps.new_zeros((B, N, N), dtype=self._ts_w.dtype)
        for b in range(B):
            for i in range(N):
                for j in range(N):
                    dt = abs(float(timestamps[b, i].item()) - float(timestamps[b, j].item()))
                    bucket = int(math.log2(max(dt, 1.0)))
                    bucket = max(0, min(self.num_buckets, bucket))
                    pos_idx = i - j + (self.max_seq_len - 1)
                    out[b, i, j] = self._ts_w[bucket] + self._pos_w[pos_idx]
        return out
