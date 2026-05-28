"""Right-pad collate fns for sequential HSTU batches (mirrors upstream
``generative_recommenders/research/data/reco_dataset.py``).

Train collate produces:
  past_ids        [B, N]  int64   — right-padded with 0
  past_timestamps [B, N]  int64
  supervision_ids [B, N]  int64   — past_ids shifted left by one (next item),
                                    final position = 0 (no supervision)
  past_lengths    [B]     int64
  next_item       [B]     float32 — placeholder so MultiTaskLoss-style code
                                    that filters loss_weights still has a key

Eval collate additionally returns:
  target_ids        [B] int64
  target_timestamps [B] int64
"""
from __future__ import annotations

import numpy as np
import torch


def collate_sequential_train(
    samples: list[dict], max_sequence_length: int,
) -> dict[str, torch.Tensor]:
    B = len(samples)
    N = max_sequence_length
    past_ids = np.zeros((B, N), dtype=np.int64)
    past_ts = np.zeros((B, N), dtype=np.int64)
    sup_ids = np.zeros((B, N), dtype=np.int64)
    past_lens = np.zeros((B,), dtype=np.int64)

    for i, s in enumerate(samples):
        ids = s["past_ids"]
        ts = s["past_timestamps"]
        L = len(ids)
        past_lens[i] = L
        past_ids[i, :L] = ids
        past_ts[i, :L] = ts
        if L > 1:
            sup_ids[i, : L - 1] = ids[1:]

    return {
        "past_ids": torch.from_numpy(past_ids),
        "past_timestamps": torch.from_numpy(past_ts),
        "supervision_ids": torch.from_numpy(sup_ids),
        "past_lengths": torch.from_numpy(past_lens),
        "next_item": torch.zeros((B,), dtype=torch.float32),
    }


def collate_sequential_eval(
    samples: list[dict], max_sequence_length: int,
) -> dict[str, torch.Tensor]:
    B = len(samples)
    N = max_sequence_length
    past_ids = np.zeros((B, N), dtype=np.int64)
    past_ts = np.zeros((B, N), dtype=np.int64)
    sup_ids = np.zeros((B, N), dtype=np.int64)
    past_lens = np.zeros((B,), dtype=np.int64)
    target_ids = np.zeros((B,), dtype=np.int64)
    target_ts = np.zeros((B,), dtype=np.int64)

    for i, s in enumerate(samples):
        ids = s["past_ids"]
        ts = s["past_timestamps"]
        L = len(ids)
        past_lens[i] = L
        past_ids[i, :L] = ids
        past_ts[i, :L] = ts
        if L > 1:
            sup_ids[i, : L - 1] = ids[1:]
        target_ids[i] = s["target_id"]
        target_ts[i] = s["target_timestamp"]
        # Match upstream: scatter target timestamp into past_timestamps at
        # past_lengths so the relative-bias `ext[i+1] - ts[j]` at the query
        # position (i = past_lengths-1) sees `target_ts - ts[j]` — same as
        # the training-time bias. Without this, eval uses Δt = 0 - ts[j] at
        # the query row, a train/eval distribution shift that hurts ranking.
        if L < N:
            past_ts[i, L] = target_ts[i]

    return {
        "past_ids": torch.from_numpy(past_ids),
        "past_timestamps": torch.from_numpy(past_ts),
        "supervision_ids": torch.from_numpy(sup_ids),
        "past_lengths": torch.from_numpy(past_lens),
        "target_ids": torch.from_numpy(target_ids),
        "target_timestamps": torch.from_numpy(target_ts),
        "next_item": torch.zeros((B,), dtype=torch.float32),
    }
