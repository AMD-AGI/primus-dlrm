"""Relative time-and-position bias added to HSTU attention scores.

Reimplementation of the canonical ``RelativeBucketedTimeAndPositionBasedBias``
from the HSTU paper. Two learned parameter vectors:

  _ts_w[k]   for k in [0, num_buckets]               — log-2 time-delta buckets
  _pos_w[k]  for k in [0, 2*max_seq_len-2]           — signed position offsets

For each (i, j) the bias is ``_ts_w[bucket(|t_i - t_j|)] + _pos_w[i - j + L - 1]``
where ``bucket(d) = floor(log2(max(d, 1)))`` clamped to ``[0, num_buckets]``.
The result is added directly to QK attention scores BEFORE the SiLU
normalization (canonical formulation; see hstu.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class RelativeBucketedTimeAndPositionBasedBias(nn.Module):
    def __init__(
        self,
        max_seq_len: int,
        num_buckets: int = 128,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.num_buckets = num_buckets
        self._ts_w = nn.Parameter(torch.empty(num_buckets + 1))
        self._pos_w = nn.Parameter(torch.empty(2 * max_seq_len - 1))
        nn.init.normal_(self._ts_w, mean=0.0, std=init_std)
        nn.init.normal_(self._pos_w, mean=0.0, std=init_std)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        """Build the [B, N, N] additive bias.

        Args:
            timestamps: [B, N] int/float tensor of per-token timestamps.

        Returns:
            [B, N, N] bias tensor in the same dtype as ``self._ts_w``.
        """
        B, N = timestamps.shape
        device = timestamps.device

        dt = (timestamps.unsqueeze(-1) - timestamps.unsqueeze(-2)).abs().to(torch.float32)
        bucket = torch.log2(dt.clamp_min(1.0)).long().clamp_(0, self.num_buckets)
        ts_bias = self._ts_w[bucket]

        idx = torch.arange(N, device=device)
        pos_offset = idx.unsqueeze(-1) - idx.unsqueeze(-2) + (self.max_seq_len - 1)
        pos_bias = self._pos_w[pos_offset]

        return ts_bias + pos_bias
