"""HSTU canonical next-item transducer.

Forward contract:
  batch:
    past_ids        [B, N]  int64   — right-padded with 0
    past_timestamps [B, N]  int/float — per-token timestamps (seconds)
    supervision_ids [B, N]  int64    — right-shifted past_ids (next-item AR)
  output:
    {
      "seq_embeddings":  [B, N, D],   — L2-normalized along D (canonical
                                       L2NormEmbeddingPostprocessor)
      "supervision_ids": [B, N],          — passed through for the loss
      "valid_mask":      [B, N] bool,     — True at non-padding positions
    }

The loss (``SampledSoftmaxLoss``) is computed externally so the optimizer/loss
selection stays a single config flag. The loss/eval is expected to L2-normalize
item embeddings before scoring (matching gin item_l2_norm=True), making the
effective scoring function a cosine similarity scaled by 1/temperature.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from primus_dlrm.config import Config
from primus_dlrm.models.base import BaseModel
from primus_dlrm.models.hstu.position_encoder import (
    RelativeBucketedTimeAndPositionBasedBias,
)
from primus_dlrm.models.hstu.stu import STUStack


def _truncated_normal_(
    tensor: torch.Tensor, mean: float = 0.0, std: float = 0.02, cutoff: float = 2.0
) -> torch.Tensor:
    """In-place truncated normal at ±cutoff·std (canonical init for item embed)."""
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


class HSTUTransducer(BaseModel):
    """Canonical HSTU sequential next-item model.

    The item embedding table is dense (single Embedding with padding_idx=0)
    and is shared with the SampledSoftmaxLoss as the negative source. Cross
    features / behavior pools / KJT are NOT used in canonical mode.
    """

    def __init__(
        self,
        config: Config,
        device: torch.device | None = None,
        meta_device: bool = False,
    ):
        super().__init__()
        self.config = config
        hc = config.model.hstu
        num_items = self._infer_num_items(config)
        self.num_items = num_items

        if device is None:
            device = torch.device("cpu")
        emb_device = torch.device("meta") if meta_device else device

        self.item_embedding = nn.Embedding(
            num_items + 1, hc.d_model, padding_idx=0, device=emb_device,
        )
        if not meta_device:
            _truncated_normal_(self.item_embedding.weight, mean=0.0, std=hc.init_std)
            with torch.no_grad():
                self.item_embedding.weight[0].zero_()

        self.stack = STUStack(hc).to(device)

        self.relative_bias: RelativeBucketedTimeAndPositionBasedBias | None = None
        if hc.use_relative_time_pos_bias:
            self.relative_bias = RelativeBucketedTimeAndPositionBasedBias(
                max_seq_len=hc.max_seq_len,
                num_buckets=hc.num_time_buckets,
                init_std=hc.init_std,
            ).to(device)

        self._embed_scale = math.sqrt(hc.d_model)
        # L2-norm postproc on encoder output (canonical L2NormEmbeddingPostprocessor,
        # eps=1e-6). Upstream gin sets user_embedding_norm="l2_norm" for ML-1M, so
        # the per-user query is normalized before being scored. Disabling this
        # turns scoring into raw dot product which saturates softmax and shrinks
        # within-top-K ranking signal (NDCG@10 short / HR close).
        self._output_l2_eps: float = 1.0e-6

    @staticmethod
    def _infer_num_items(config: Config) -> int:
        sd = config.data.sequential
        defaults = {"ml-1m": 3706, "ml-20m": 26744}
        if config.model.embedding_tables:
            return config.model.embedding_tables[0].num_embeddings
        if sd.dataset_name in defaults:
            return defaults[sd.dataset_name]
        raise ValueError(
            f"Cannot infer num_items for sequential dataset '{sd.dataset_name}'. "
            "Set model.embedding_tables[0].num_embeddings."
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        past_ids = batch["past_ids"]
        valid_mask = past_ids != 0

        x = self.item_embedding(past_ids) * self._embed_scale

        rel = None
        if self.relative_bias is not None:
            rel = self.relative_bias(batch["past_timestamps"])

        seq = self.stack(x, valid_mask, relative_bias=rel, causal=True)

        # Canonical L2NormEmbeddingPostprocessor: x / clamp(||x||_2, min=eps).
        # Applied per-position; downstream loss/eval will normalize item rows
        # similarly so the scoring function is cosine-similarity / temperature.
        seq = seq / torch.clamp(
            torch.linalg.norm(seq, ord=2, dim=-1, keepdim=True),
            min=self._output_l2_eps,
        )

        return {
            "seq_embeddings": seq,
            "supervision_ids": batch["supervision_ids"],
            "valid_mask": valid_mask,
        }
