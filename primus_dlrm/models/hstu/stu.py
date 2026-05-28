"""STULayer / STUStack — the per-block HSTU attention.

One block (canonical):
  1. normed = LayerNorm(x, eps=1e-6)
  2. fused Linear -> split, SiLU each chunk -> U, V, Q, K
  3. scores = einsum("bnhd,bmhd->bhnm", Q, K)  (+ optional relative bias)
  4. attn   = SiLU(scores) / max_seq_len * mask
  5. out    = einsum("bhnm,bmhd->bnhd", attn, V) -> (B, N, H*hidden)
  6. out    = LayerNorm(out, eps=1e-6) * U
  7. out    = Linear(Dropout(out)) + x        (residual after output linear)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from primus_dlrm.config import HSTUConfig


class STULayer(nn.Module):
    def __init__(self, hc: HSTUConfig):
        super().__init__()
        self.d_model = hc.d_model
        self.num_heads = hc.num_heads
        self.attn_dim = hc.attention_dim
        self.hidden_dim = hc.hidden_dim
        self.dropout_p = hc.dropout

        proj_out = (2 * hc.hidden_dim + 2 * hc.attention_dim) * hc.num_heads
        self._uvqk = nn.Linear(hc.d_model, proj_out, bias=True)
        self._o = nn.Linear(hc.hidden_dim * hc.num_heads, hc.d_model, bias=True)
        self._norm_input = nn.LayerNorm(hc.d_model, eps=hc.layer_norm_eps)
        self._norm_attn = nn.LayerNorm(hc.hidden_dim * hc.num_heads, eps=hc.layer_norm_eps)

        nn.init.normal_(self._uvqk.weight, mean=0.0, std=hc.init_std)
        nn.init.zeros_(self._uvqk.bias)
        nn.init.xavier_uniform_(self._o.weight)
        nn.init.zeros_(self._o.bias)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        relative_bias: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, Da, Dv = self.num_heads, self.attn_dim, self.hidden_dim

        normed = self._norm_input(x)
        uvqk = F.silu(self._uvqk(normed))
        U, V, Q, K = uvqk.split(
            [H * Dv, H * Dv, H * Da, H * Da], dim=-1,
        )
        Q = Q.view(B, N, H, Da)
        K = K.view(B, N, H, Da)
        V = V.view(B, N, H, Dv)

        scores = torch.einsum("bnhd,bmhd->bhnm", Q, K)
        if relative_bias is not None:
            scores = scores + relative_bias.unsqueeze(1)

        attn = F.silu(scores) / float(N)

        pair_valid = valid_mask.unsqueeze(-1) & valid_mask.unsqueeze(-2)  # [B, N, N]
        if causal:
            causal_mask = torch.ones(N, N, dtype=torch.bool, device=x.device).tril()
            pair_valid = pair_valid & causal_mask
        attn = attn * pair_valid.unsqueeze(1).to(attn.dtype)

        out = torch.einsum("bhnm,bmhd->bnhd", attn, V).reshape(B, N, H * Dv)
        out = self._norm_attn(out) * U
        if self.dropout_p > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout_p, training=True)
        out = self._o(out)
        return out + x


class STUStack(nn.Module):
    def __init__(self, hc: HSTUConfig):
        super().__init__()
        self.layers = nn.ModuleList([STULayer(hc) for _ in range(hc.n_layers)])

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        relative_bias: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, valid_mask, relative_bias=relative_bias, causal=causal)
        return x
