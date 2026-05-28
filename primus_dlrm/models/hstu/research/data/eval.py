"""Full-vocabulary ranking eval for HSTU canonical mode.

For each user we score the last valid query embedding against the full item
embedding table, mask items the user has already seen (and id 0 padding),
then compute HR@K, NDCG@K, MRR over the held-out target.

This mirrors the canonical generative-recommenders eval contract:
  - L2-normalize the item table before scoring (canonical
    ``get_eval_state`` calls ``negatives_sampler.normalize_embeddings`` on
    every item lookup; gin sets ``item_l2_norm=True``). The query is already
    L2-normalized by the transducer's output postproc, so this is cosine
    similarity. Skipping this asymmetry is the primary cause of NDCG@10
    being short while HR@K stays close to upstream.
  - Dense dot product against the full vocab (no sampling at eval time).
  - Seen-item filter: training-history items are excluded from the top-K.
  - Single held-out target per user; metrics averaged over the batch.

The trainer accumulates per-batch metric sums + a count and reduces at the
end of the epoch.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RankingMetricSums:
    """Accumulators reduced across ranks at the end of eval.

    Tracks HR@{10,50,200} and NDCG@{10,50,200} to align with the full set of
    metrics reported in the upstream generative-recommenders README.
    """

    hr_at_10: float = 0.0
    hr_at_50: float = 0.0
    hr_at_200: float = 0.0
    ndcg_at_10: float = 0.0
    ndcg_at_50: float = 0.0
    ndcg_at_200: float = 0.0
    mrr: float = 0.0
    num_users: int = 0

    def add(self, other: "RankingMetricSums") -> None:
        self.hr_at_10 += other.hr_at_10
        self.hr_at_50 += other.hr_at_50
        self.hr_at_200 += other.hr_at_200
        self.ndcg_at_10 += other.ndcg_at_10
        self.ndcg_at_50 += other.ndcg_at_50
        self.ndcg_at_200 += other.ndcg_at_200
        self.mrr += other.mrr
        self.num_users += other.num_users

    def as_dict(self) -> dict[str, float]:
        n = max(self.num_users, 1)
        return {
            "HR@10": self.hr_at_10 / n,
            "HR@50": self.hr_at_50 / n,
            "HR@200": self.hr_at_200 / n,
            "NDCG@10": self.ndcg_at_10 / n,
            "NDCG@50": self.ndcg_at_50 / n,
            "NDCG@200": self.ndcg_at_200 / n,
            "MRR": self.mrr / n,
            "num_users": float(self.num_users),
        }


def _last_valid_index(valid_mask: torch.Tensor) -> torch.Tensor:
    """Index of the rightmost True per row in [B, N] -> [B]."""
    B, N = valid_mask.shape
    idx = torch.arange(N, device=valid_mask.device).unsqueeze(0).expand(B, N)
    masked = torch.where(valid_mask, idx, torch.full_like(idx, -1))
    return masked.max(dim=1).values


def evaluate_batch_full_vocab(
    seq_embeddings: torch.Tensor,        # [B, N, D]
    valid_mask: torch.Tensor,            # [B, N] bool
    target_ids: torch.Tensor,            # [B] long
    past_ids: torch.Tensor,              # [B, N] long
    item_embedding_weight: torch.Tensor, # [V+1, D]
    k_values: tuple[int, ...] = (10, 50, 200),
) -> RankingMetricSums:
    B, N, D = seq_embeddings.shape
    device = seq_embeddings.device
    V_plus_1 = item_embedding_weight.shape[0]

    last_idx = _last_valid_index(valid_mask)
    safe_idx = last_idx.clamp_min(0)
    query = seq_embeddings[torch.arange(B, device=device), safe_idx]  # [B, D]

    item_w = item_embedding_weight / torch.clamp(
        torch.linalg.norm(item_embedding_weight, ord=2, dim=-1, keepdim=True),
        min=1.0e-6,
    )
    logits = query @ item_w.t()                                    # [B, V+1]

    logits[:, 0] = float("-inf")
    rows = torch.arange(B, device=device).unsqueeze(1).expand_as(past_ids)
    logits[rows, past_ids] = float("-inf")
    logits[:, 0] = float("-inf")

    target_logits = logits.gather(1, target_ids.unsqueeze(1)).squeeze(1)  # [B]
    rank = (logits > target_logits.unsqueeze(1)).sum(dim=1) + 1     # [B] long

    user_valid = last_idx >= 0
    rank = rank[user_valid]
    n_users = int(user_valid.sum().item())
    if n_users == 0:
        return RankingMetricSums()

    rank_f = rank.to(torch.float64)
    inv_log2 = 1.0 / torch.log2(rank_f + 1.0)
    zeros = torch.zeros_like(rank_f)
    hr_at_10 = float((rank <= 10).sum().item())
    hr_at_50 = float((rank <= 50).sum().item())
    hr_at_200 = float((rank <= 200).sum().item())
    ndcg_at_10 = float(torch.where(rank <= 10, inv_log2, zeros).sum().item())
    ndcg_at_50 = float(torch.where(rank <= 50, inv_log2, zeros).sum().item())
    ndcg_at_200 = float(torch.where(rank <= 200, inv_log2, zeros).sum().item())
    mrr = float((1.0 / rank_f).sum().item())

    return RankingMetricSums(
        hr_at_10=hr_at_10,
        hr_at_50=hr_at_50,
        hr_at_200=hr_at_200,
        ndcg_at_10=ndcg_at_10,
        ndcg_at_50=ndcg_at_50,
        ndcg_at_200=ndcg_at_200,
        mrr=mrr,
        num_users=n_users,
    )
