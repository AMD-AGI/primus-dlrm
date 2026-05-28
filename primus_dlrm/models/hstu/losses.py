"""Sampled-softmax loss for canonical HSTU training.

Reimplementation of the canonical generative-recommenders sampled-softmax:
  - Per-position, draw K uniform negatives from [1, num_items+1)  (i.e. the
    valid item id range; never id 0 which is the padding row).
  - L2-normalize the positive and negative item embeddings before scoring
    (canonical ``item_l2_norm=True``, eps=1e-6 from the ML-1M gin).
    The query has already been L2-normalized in the transducer's output
    postproc, so the dot product is effectively a cosine similarity.
  - Replace collisions with the positive id by a large-negative logit so they
    contribute ~0 weight in the softmax.
  - Positive logit and negative logits both divided by ``temperature``.
  - CE over the [1 + K]-way classification with the positive at index 0.
  - Mask out padding positions (supervision_id == 0).

The loss reads the item embedding table directly so the positive/negative
logits come from the same weight matrix the model is updating.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SampledSoftmaxLoss(nn.Module):
    def __init__(
        self,
        num_items: int,
        num_negatives: int = 128,
        temperature: float = 0.05,
        collision_logit: float = -5.0e4,
        sampling_strategy: str = "uniform",
    ):
        super().__init__()
        if sampling_strategy != "uniform":
            raise ValueError(
                f"Only sampling_strategy='uniform' is implemented "
                f"(matches canonical 'local'); got {sampling_strategy!r}."
            )
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.temperature = temperature
        self.collision_logit = collision_logit
        # Canonical item_l2_norm=True, l2_norm_eps=1e-6 (gin hstu-sampled-softmax-n128-final).
        self.l2_norm_eps: float = 1.0e-6

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor] | None = None,
        item_embedding_weight: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Args:
            predictions: must contain
                seq_embeddings  [B, N, D]
                supervision_ids [B, N]  long  (0 = padding)
                valid_mask      [B, N]  bool
            labels: ignored (kept for the MultiTaskLoss-compatible signature).
            item_embedding_weight: [V+1, D]. Required.

        Returns:
            (total_loss, {"next_item": total_loss}) for trainer-side logging.
        """
        if item_embedding_weight is None:
            raise ValueError(
                "SampledSoftmaxLoss requires item_embedding_weight (the model's "
                "item embedding table) to score positives and negatives."
            )

        seq = predictions["seq_embeddings"]
        sup = predictions["supervision_ids"]
        valid = predictions["valid_mask"]
        B, N, D = seq.shape
        K = self.num_negatives

        # L2-normalize the positive item embedding (canonical
        # negatives_sampler.normalize_embeddings on supervision_embeddings).
        sup_emb = item_embedding_weight[sup]
        sup_emb = sup_emb / torch.clamp(
            torch.linalg.norm(sup_emb, ord=2, dim=-1, keepdim=True),
            min=self.l2_norm_eps,
        )
        pos_logit = (seq * sup_emb).sum(-1) / self.temperature  # [B, N]

        # Sample over valid item ids only ([1, num_items+1)). The canonical
        # LocalNegativesSampler indexes into _all_item_ids — a tensor of the
        # surviving valid ids — so id 0 (padding row, zero vector) is never
        # returned. Exposing id 0 here injects a "free" hard-negative whose
        # score is always 0 and bleeds gradient mass away from real items.
        neg_ids = torch.randint(
            low=1, high=self.num_items + 1, size=(B, N, K),
            device=seq.device, dtype=torch.long,
        )
        collision = neg_ids == sup.unsqueeze(-1)

        neg_emb = item_embedding_weight[neg_ids]               # [B, N, K, D]
        # L2-normalize negative item embeddings (canonical normalize_embeddings).
        neg_emb = neg_emb / torch.clamp(
            torch.linalg.norm(neg_emb, ord=2, dim=-1, keepdim=True),
            min=self.l2_norm_eps,
        )
        neg_logits = torch.einsum("bnd,bnkd->bnk", seq, neg_emb) / self.temperature
        neg_logits = neg_logits.masked_fill(collision, self.collision_logit)

        all_logits = torch.cat([pos_logit.unsqueeze(-1), neg_logits], dim=-1)  # [B, N, K+1]
        ce = -F.log_softmax(all_logits, dim=-1)[..., 0]                       # [B, N]

        weights = valid.to(ce.dtype)
        denom = weights.sum().clamp_min(1.0)
        total_loss = (ce * weights).sum() / denom

        return total_loss, {"next_item": total_loss.detach()}
