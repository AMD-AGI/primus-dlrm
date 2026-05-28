"""Output postprocessors for sequential HSTU (mirrors upstream
``generative_recommenders/research/modeling/sequential/output_postprocessors.py``).

Canonical postprocessor for ML-1M / ML-20M is ``L2NormEmbeddingPostprocessor``:
the per-position encoder output is L2-normalized along the embedding dim. The
loss/eval normalize item rows the same way, so the dot product becomes cosine
similarity (then scaled by 1/temperature in the loss).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class L2NormEmbeddingPostprocessor(nn.Module):
    def __init__(self, eps: float = 1.0e-6) -> None:
        super().__init__()
        self._eps = eps

    def forward(self, seq_embeddings: torch.Tensor) -> torch.Tensor:
        return seq_embeddings / torch.clamp(
            torch.linalg.norm(seq_embeddings, ord=2, dim=-1, keepdim=True),
            min=self._eps,
        )
