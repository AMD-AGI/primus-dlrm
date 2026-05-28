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
    """Accumulators reduced across ranks at the end of eval."""

    hr_at_10: float = 0.0
    hr_at_50: float = 0.0
    ndcg_at_10: float = 0.0
    mrr: float = 0.0
    num_users: int = 0

    def add(self, other: "RankingMetricSums") -> None:
        self.hr_at_10 += other.hr_at_10
        self.hr_at_50 += other.hr_at_50
        self.ndcg_at_10 += other.ndcg_at_10
        self.mrr += other.mrr
        self.num_users += other.num_users

    def as_dict(self) -> dict[str, float]:
        n = max(self.num_users, 1)
        return {
            "HR@10": self.hr_at_10 / n,
            "HR@50": self.hr_at_50 / n,
            "NDCG@10": self.ndcg_at_10 / n,
            "MRR": self.mrr / n,
            "num_users": float(self.num_users),
        }


def _last_valid_index(valid_mask: torch.Tensor) -> torch.Tensor:
    """Index of the rightmost True per row in [B, N] -> [B]."""
    B, N = valid_mask.shape
    idx = torch.arange(N, device=valid_mask.device).unsqueeze(0).expand(B, N)
    masked = torch.where(valid_mask, idx, torch.full_like(idx, -1))
    return masked.max(dim=1).values  # [-1 only if user is fully padded]


def evaluate_batch_full_vocab(
    seq_embeddings: torch.Tensor,        # [B, N, D]
    valid_mask: torch.Tensor,            # [B, N] bool
    target_ids: torch.Tensor,            # [B] long  (held-out positive)
    past_ids: torch.Tensor,              # [B, N] long  (training history; 0 = pad)
    item_embedding_weight: torch.Tensor, # [V+1, D]
    k_values: tuple[int, ...] = (10, 50),
) -> RankingMetricSums:
    """Compute per-user HR@K / NDCG@10 / MRR on a single batch.

    Per-user procedure:
      1. Take the embedding at the last valid position as the query.
      2. Score against the full item table: logits = query @ W.T  [V+1]
      3. Mask padding id 0 with -inf so it can't be ranked.
      4. Mask all items the user has already seen (past_ids) with -inf so
         the model can't "win" by re-recommending a known item.
      5. Rank = 1 + #items with logit strictly greater than the target's logit.
      6. HR@K = (rank <= K); NDCG@10 = 1/log2(rank+1) if rank<=10; MRR = 1/rank.
    """
    B, N, D = seq_embeddings.shape
    device = seq_embeddings.device
    V_plus_1 = item_embedding_weight.shape[0]

    last_idx = _last_valid_index(valid_mask)                       # [B]
    safe_idx = last_idx.clamp_min(0)
    # Query is already L2-normalized by HSTUTransducer's output postproc.
    query = seq_embeddings[torch.arange(B, device=device), safe_idx]  # [B, D]

    # L2-normalize the item table (canonical item_l2_norm=True). The padding
    # row (id 0) is the zero vector; clamping the norm to eps keeps it finite
    # and it will then be re-masked to -inf below anyway.
    item_w = item_embedding_weight / torch.clamp(
        torch.linalg.norm(item_embedding_weight, ord=2, dim=-1, keepdim=True),
        min=1.0e-6,
    )
    logits = query @ item_w.t()                                    # [B, V+1]

    logits[:, 0] = float("-inf")
    rows = torch.arange(B, device=device).unsqueeze(1).expand_as(past_ids)
    logits[rows, past_ids] = float("-inf")
    logits[:, 0] = float("-inf")  # re-mask in case past_ids contained 0s

    target_logits = logits.gather(1, target_ids.unsqueeze(1)).squeeze(1)  # [B]
    # rank: number of items strictly above the target, +1 for 1-based rank.
    rank = (logits > target_logits.unsqueeze(1)).sum(dim=1) + 1     # [B] long

    # Drop users with no valid history (last_idx == -1) — shouldn't happen
    # in normal eval batches but guard anyway.
    user_valid = last_idx >= 0
    rank = rank[user_valid]
    n_users = int(user_valid.sum().item())
    if n_users == 0:
        return RankingMetricSums()

    rank_f = rank.to(torch.float64)
    hr_at_10 = float((rank <= 10).sum().item())
    hr_at_50 = float((rank <= 50).sum().item())
    ndcg_at_10 = float(
        torch.where(rank <= 10, 1.0 / torch.log2(rank_f + 1.0), torch.zeros_like(rank_f)).sum().item()
    )
    mrr = float((1.0 / rank_f).sum().item())

    return RankingMetricSums(
        hr_at_10=hr_at_10,
        hr_at_50=hr_at_50,
        ndcg_at_10=ndcg_at_10,
        mrr=mrr,
        num_users=n_users,
    )
