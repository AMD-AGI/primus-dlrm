"""Input feature preprocessors for sequential HSTU (mirrors upstream
``generative_recommenders/research/modeling/sequential/input_features_preprocessors.py``).

Canonical preprocessor for ML-1M / ML-20M:
  ``user_embeddings = past_embeddings * sqrt(D) + pos_emb(arange(N))``
  ``user_embeddings = Dropout(p=dropout_rate)(user_embeddings)``
  ``user_embeddings *= (past_ids != 0)``  # zero out padding positions

Reproduced from the published HSTU canonical preprocessing math; no upstream
code vendored.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _truncated_normal_(
    tensor: torch.Tensor, mean: float = 0.0, std: float = 0.02, cutoff: float = 2.0
) -> torch.Tensor:
    """In-place truncated normal at ±cutoff·std."""
    with torch.no_grad():
        tensor.normal_(mean=mean, std=std)
        lo, hi = mean - cutoff * std, mean + cutoff * std
        for _ in range(8):
            mask = (tensor < lo) | (tensor > hi)
            n = int(mask.sum().item())
            if n == 0:
                break
            tensor[mask] = torch.empty(n, dtype=tensor.dtype, device=tensor.device).normal_(
                mean=mean, std=std,
            )
        tensor.clamp_(lo, hi)
    return tensor


class LearnablePositionalEmbeddingInputFeaturesPreprocessor(nn.Module):
    """Canonical input preprocessor used for both ML-1M and ML-20M.

    Init: pos_emb ~ truncated_normal(0, sqrt(1/D), cutoff=2σ), matching upstream.

    Forward inputs:
      past_lengths: [B] long (unused here; passed through)
      past_ids:     [B, N] long (0 = padding)
      past_embeddings: [B, N, D]
      past_payloads: dict (unused here)
    Returns:
      (past_lengths, user_embeddings, valid_mask_float)
      user_embeddings: [B, N, D] — scaled, pos-encoded, dropped, pad-zeroed
      valid_mask_float: [B, N, 1] (kept for caller compatibility)
    """

    def __init__(
        self,
        max_sequence_len: int,
        embedding_dim: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        self._embedding_dim = embedding_dim
        self._max_sequence_len = max_sequence_len
        self._dropout_rate = dropout_rate
        self._pos_emb = nn.Embedding(max_sequence_len, embedding_dim)
        self._emb_dropout = nn.Dropout(p=dropout_rate)
        _truncated_normal_(
            self._pos_emb.weight.data,
            mean=0.0,
            std=math.sqrt(1.0 / embedding_dim),
        )

    def forward(
        self,
        past_lengths: torch.Tensor | None,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        B, N = past_ids.shape
        pos_idx = torch.arange(N, device=past_ids.device).unsqueeze(0).expand(B, N)
        user_embeddings = past_embeddings * math.sqrt(self._embedding_dim) + self._pos_emb(pos_idx)
        user_embeddings = self._emb_dropout(user_embeddings)

        valid_mask = (past_ids != 0).unsqueeze(-1).to(user_embeddings.dtype)  # [B, N, 1]
        user_embeddings = user_embeddings * valid_mask
        return past_lengths, user_embeddings, valid_mask
