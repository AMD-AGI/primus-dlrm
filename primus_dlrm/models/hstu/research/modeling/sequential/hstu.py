"""HSTU canonical sequential model (mirrors upstream
``generative_recommenders/research/modeling/sequential/hstu.py``).

Contains, in one module to match the upstream file:
  - ``RelativeBucketedTimeAndPositionBasedBias``  — relative time/position bias
    added to QK scores before the SiLU normalization.
  - ``STULayer``                                  — one HSTU attention block.
  - ``STUStack``                                  — N stacked STULayers.
  - ``HSTUTransducer``                            — Primus-side wrapper that
    owns the item embedding table, the input feature preprocessor (sqrt(D)
    scale + learned positional embedding + dropout + pad re-zero), the STU
    stack, and the L2-norm output postprocessor. Returns the dict the loss /
    eval consume.

Reimplemented from the HSTU paper math; no upstream code is vendored.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from primus_dlrm.config import Config, HSTUConfig
from primus_dlrm.models.base import BaseModel
from primus_dlrm.models.hstu.research.modeling.sequential.input_features_preprocessors import (
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)
from primus_dlrm.models.hstu.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
)


class RelativeBucketedTimeAndPositionBasedBias(nn.Module):
    """Learned relative time + position bias — canonical upstream form.

    Mirrors ``RelativeBucketedTimeAndPositionBasedBias`` from upstream's
    ``research/modeling/sequential/hstu.py`` byte-for-byte:

      - Time delta is the *shifted* form ``ts[i+1] - ts[j]`` (where ts is right-
        extended by repeating its last column so the i+1 index is in-bounds).
        Not symmetric ``|ts[i] - ts[j]|``.
      - Bucketization is ``floor(log(|x|.clamp(min=1)) / 0.301)`` — natural log
        divided by log10(2). Note: NOT log2; this is a quirky bucket spacing
        that compresses the index ~2.3x vs log2 (i.e. log_{e^0.301}(x)).
      - Position index uses upstream's pad/repeat/reshape pattern, which yields
        ``M[i, j] = pos_w[j - i + N - 1]``.
      - Bias buffer size is ``2N - 1`` over ``N = max_seq_len`` (no max_output_len
        accounting; our pipeline doesn't have separate output positions).

    The README numbers are produced by this exact form, so deviating from it
    forfeits bit-match. If metrics regress under this form vs a divergent
    "works in our pipeline" form, the bug is elsewhere in our pipeline (input
    preprocessor / dropout / init / data layout), not here.
    """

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
        B, N_in = timestamps.shape
        N = self.max_seq_len
        # Right-pad timestamps with their last column so [:, 1:] is in-bounds.
        # Upstream uses all_timestamps[:, N-1:N]; if N_in < N we use the actual
        # last column to keep semantics on shorter inputs.
        last_col = timestamps[:, N_in - 1 : N_in]
        ext = torch.cat([timestamps, last_col], dim=1)  # [B, N_in + 1]
        delta = ext[:, 1:].unsqueeze(2) - ext[:, :-1].unsqueeze(1)  # [B, N_in, N_in]
        delta = delta.to(torch.float32)

        # Canonical bucketization: log(|x|.clamp(min=1)) / 0.301 (natural log /
        # log10(2)). Quirky non-log2 spacing — see class docstring.
        bucket = (torch.log(delta.abs().clamp(min=1.0)) / 0.301).long()
        bucket = bucket.clamp(min=0, max=self.num_buckets).detach()
        ts_bias = torch.index_select(
            self._ts_w, dim=0, index=bucket.view(-1)
        ).view(B, N_in, N_in)

        # Canonical pos-bias via pad/repeat/reshape -> M[i, j] = pos_w[j-i+N-1].
        t = F.pad(self._pos_w[: 2 * N - 1], [0, N]).repeat(N)
        t = t[..., : -N].reshape(1, N, 3 * N - 2)
        r = (2 * N - 1) // 2
        pos_bias_full = t[:, :, r:-r]  # [1, N, N]
        # Slice to N_in for runtime sequences shorter than max_seq_len.
        pos_bias = pos_bias_full[:, :N_in, :N_in]

        return ts_bias + pos_bias


class STULayer(nn.Module):
    """One HSTU attention block.

    Pre-norm + fused UVQK linear with SiLU on all four chunks; attention is
    ``SiLU(QKᵀ)/N · Mask · V``; gated output ``LayerNorm(attn) * U``; dropout;
    output linear; residual.
    """

    def __init__(self, hc: HSTUConfig):
        super().__init__()
        self.d_model = hc.d_model
        self.num_heads = hc.num_heads
        self.attn_dim = hc.attention_dim
        self.hidden_dim = hc.hidden_dim
        self.dropout_p = hc.dropout

        proj_out = (2 * hc.hidden_dim + 2 * hc.attention_dim) * hc.num_heads
        # Upstream `SequentialTransductionUnitJagged` uses a raw Parameter for
        # _uvqk (no bias) — `torch.mm(normed_x, self._uvqk)` followed by SiLU.
        # Using nn.Linear with bias=True adds a learnable bias term not in
        # upstream's math; even zero-init it drifts during training and
        # shifts the gated output, costing HR@K. Match by holding _uvqk as a
        # Parameter and dropping the bias.
        self._uvqk = nn.Parameter(torch.empty(hc.d_model, proj_out))
        self._o = nn.Linear(hc.hidden_dim * hc.num_heads, hc.d_model, bias=True)
        self._norm_input = nn.LayerNorm(hc.d_model, eps=hc.layer_norm_eps)
        self._norm_attn = nn.LayerNorm(hc.hidden_dim * hc.num_heads, eps=hc.layer_norm_eps)

        nn.init.normal_(self._uvqk, mean=0.0, std=hc.init_std)
        nn.init.xavier_uniform_(self._o.weight)
        nn.init.zeros_(self._o.bias)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        relative_bias: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, Da, Dv = self.num_heads, self.attn_dim, self.hidden_dim

        normed = self._norm_input(x)
        uvqk = F.silu(normed @ self._uvqk)
        U, V, Q, K = uvqk.split(
            [H * Dv, H * Dv, H * Da, H * Da], dim=-1,
        )
        Q = Q.view(B, N, H, Da)
        K = K.view(B, N, H, Da)
        V = V.view(B, N, H, Dv)

        scores = torch.einsum("bnhd,bmhd->bhnm", Q, K)
        if relative_bias is not None:
            scores = scores + relative_bias.unsqueeze(1)

        attn = F.silu(scores) / float(N)

        pair_valid = valid_mask.unsqueeze(-1) & valid_mask.unsqueeze(-2)  # [B, N, N]
        if causal:
            causal_mask = torch.ones(N, N, dtype=torch.bool, device=x.device).tril()
            pair_valid = pair_valid & causal_mask
        attn = attn * pair_valid.unsqueeze(1).to(attn.dtype)

        out = torch.einsum("bhnm,bmhd->bnhd", attn, V).reshape(B, N, H * Dv)
        out = self._norm_attn(out) * U
        if self.dropout_p > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout_p, training=True)
        out = self._o(out)
        return out + x


class STUStack(nn.Module):
    def __init__(self, hc: HSTUConfig):
        super().__init__()
        self.layers = nn.ModuleList([STULayer(hc) for _ in range(hc.n_layers)])

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        relative_bias: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, valid_mask, relative_bias=relative_bias, causal=causal)
        return x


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

    Owns the item embedding (shared with the sampled-softmax loss), the input
    preprocessor (sqrt(D) scale + learned positional embedding + dropout + pad
    re-zero), the STU stack, the relative time/position bias, and the L2-norm
    output postprocessor. The loss is computed externally so the optimizer/loss
    selection stays a single config flag.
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

        # Canonical input preprocessor: sqrt(D) scale + learned positional
        # embedding (init std = sqrt(1/D)) + dropout + zero out padding rows.
        # This is what the upstream README numbers were trained with; the
        # pos_emb's wide init scale (sqrt(1/D) >> 0.02 for small D) is
        # load-bearing — see `LearnablePositionalEmbeddingInputFeaturesPreprocessor`.
        self._input_preproc = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
            max_sequence_len=hc.max_seq_len,
            embedding_dim=hc.d_model,
            dropout_rate=hc.dropout,
        ).to(device)

        self.stack = STUStack(hc).to(device)

        self.relative_bias: RelativeBucketedTimeAndPositionBasedBias | None = None
        if hc.use_relative_time_pos_bias:
            self.relative_bias = RelativeBucketedTimeAndPositionBasedBias(
                max_seq_len=hc.max_seq_len,
                num_buckets=hc.num_time_buckets,
                init_std=hc.init_std,
            ).to(device)

        # L2NormEmbeddingPostprocessor — query L2-normalized per position. The
        # loss/eval normalize item rows the same way, making the dot product a
        # cosine similarity (then scaled by 1/temperature in the loss).
        self.output_postproc = L2NormEmbeddingPostprocessor(eps=1.0e-6).to(device)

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

        item_emb = self.item_embedding(past_ids)
        _, x, _ = self._input_preproc(
            past_lengths=None,
            past_ids=past_ids,
            past_embeddings=item_emb,
            past_payloads={},
        )

        rel = None
        if self.relative_bias is not None:
            rel = self.relative_bias(batch["past_timestamps"])

        seq = self.stack(x, valid_mask, relative_bias=rel, causal=True)
        seq = self.output_postproc(seq)

        return {
            "seq_embeddings": seq,
            "supervision_ids": batch["supervision_ids"],
            "valid_mask": valid_mask,
        }
