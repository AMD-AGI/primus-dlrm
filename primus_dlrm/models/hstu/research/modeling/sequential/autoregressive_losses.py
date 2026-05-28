"""Sampled-softmax loss for canonical HSTU training (mirrors upstream
``generative_recommenders/research/modeling/sequential/autoregressive_losses.py``).

Per-position, K uniform negatives drawn from ``[1, num_items+1)`` (id 0 is
the padding row and must not be a negative). Positive + negative item
embeddings are L2-normalized before scoring (canonical
``negatives_sampler.normalize_embeddings`` / ``item_l2_norm=True``); the
query is already normalized by ``L2NormEmbeddingPostprocessor``. Logits are
divided by temperature; collisions with the positive id get a large-negative
logit so they contribute ~0 softmax weight. CE over the (1+K)-way head with
the positive at index 0. Loss masked by ``supervision_ids != 0``.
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
        if item_embedding_weight is None:
            raise ValueError(
                "SampledSoftmaxLoss requires item_embedding_weight (the model's "
                "item embedding table) to score positives and negatives."
            )

        seq = predictions["seq_embeddings"]
        sup = predictions["supervision_ids"]
        # Loss weighting follows upstream `ar_mask = supervision_ids[:, 1:] != 0`
        # — every position with a non-padding supervision label contributes,
        # which (after the keep-last-item dataset change) gives a loss term
        # at past_lengths-1 predicting the held-out target. Using
        # `past_ids != 0` here would (a) miss zero-valued sup positions at the
        # tail and (b) spuriously add a loss term at the last real position
        # whose sup is the trailing zero pad.
        valid = sup != 0
        B, N, D = seq.shape
        K = self.num_negatives

        sup_emb = item_embedding_weight[sup]
        sup_emb = sup_emb / torch.clamp(
            torch.linalg.norm(sup_emb, ord=2, dim=-1, keepdim=True),
            min=self.l2_norm_eps,
        )
        pos_logit = (seq * sup_emb).sum(-1) / self.temperature  # [B, N]

        neg_ids = torch.randint(
            low=1, high=self.num_items + 1, size=(B, N, K),
            device=seq.device, dtype=torch.long,
        )
        collision = neg_ids == sup.unsqueeze(-1)

        neg_emb = item_embedding_weight[neg_ids]               # [B, N, K, D]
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
