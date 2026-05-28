"""Right-pad collate for sequential HSTU batches.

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


def _pad_right(arr: np.ndarray, length: int, pad_value: int = 0) -> np.ndarray:
    if arr.shape[0] >= length:
        return arr[:length]
    out = np.full((length,), pad_value, dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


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
        # Supervision = next item at each position. Last position has no next
        # item so it stays 0 (masked by the loss).
        if L > 1:
            sup_ids[i, : L - 1] = ids[1:]

    return {
        "past_ids": torch.from_numpy(past_ids),
        "past_timestamps": torch.from_numpy(past_ts),
        "supervision_ids": torch.from_numpy(sup_ids),
        "past_lengths": torch.from_numpy(past_lens),
        # Placeholder label tensor; MultiTaskLoss path isn't taken in HSTU
        # mode, but a trainer that inspects ``active_tasks`` will still want
        # a per-sample label tensor by name.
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

    return {
        "past_ids": torch.from_numpy(past_ids),
        "past_timestamps": torch.from_numpy(past_ts),
        "supervision_ids": torch.from_numpy(sup_ids),
        "past_lengths": torch.from_numpy(past_lens),
        "target_ids": torch.from_numpy(target_ids),
        "target_timestamps": torch.from_numpy(target_ts),
        "next_item": torch.zeros((B,), dtype=torch.float32),
    }
