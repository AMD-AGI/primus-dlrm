"""Primus wrapper around upstream ``generative_recommenders.research`` HSTU.

Bridges the Primus dense ``batch_dict`` contract to upstream's
``SequentialFeatures`` / ``HSTU.forward`` / ``SampledSoftmaxLoss`` triple. The
trainer surface stays unchanged: ``forward(batch_dict) -> (loss, task_losses)``.

The wrapper holds the upstream ``HSTU`` instance plus the negatives sampler
and the AR loss; eval (in ``scripts/run_distributed.py``) hits the upstream
``HSTU`` directly via :pyattr:`hstu` (since upstream's eval helpers expect a
``SimilarityModule``-shaped object, which HSTU itself satisfies).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from primus_dlrm.models.hstu._bootstrap import ensure_bootstrapped


class HSTUResearchTransducer(nn.Module):
    def __init__(
        self,
        config: Any,
        device: Any = None,
        meta_device: bool = False,
        dataset_meta: Any = None,
    ) -> None:
        super().__init__()
        ensure_bootstrapped()

        # Lazy import — bootstrap must run first so the vendored package resolves.
        from generative_recommenders.research.modeling.sequential.embedding_modules import (
            LocalEmbeddingModule,
        )
        from generative_recommenders.research.modeling.sequential.features import (
            movielens_seq_features_from_row,
        )
        from generative_recommenders.research.modeling.sequential.hstu import HSTU
        from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
            LearnablePositionalEmbeddingInputFeaturesPreprocessor,
        )
        from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
            SampledSoftmaxLoss,
        )
        from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
            LocalNegativesSampler,
        )
        from generative_recommenders.research.modeling.sequential.output_postprocessors import (
            L2NormEmbeddingPostprocessor,
        )
        from generative_recommenders.research.rails.similarities.dot_product_similarity_fn import (
            DotProductSimilarity,
        )

        self._movielens_seq_features_from_row = movielens_seq_features_from_row

        hc = config.model.hstu
        sd = config.data.sequential
        ss = config.train.sampled_softmax

        # Item-vocab metadata comes from the dataset adapter
        # (``prepare_movielens_canonical``) and is plumbed through
        # ``scripts/run_distributed.py:build_model(dataset_meta=...)``.
        # ``max_item_id`` is upstream's ``num_items`` (the embedding table
        # sizes itself to ``num_items + 1`` for the padding slot internally).
        if dataset_meta is None:
            raise ValueError(
                "HSTUResearchTransducer requires dataset_meta={'max_item_id', "
                "'all_item_ids'}; ensure scripts/run_distributed.py passes the "
                "canonical bundle through build_model."
            )
        num_items: int = int(dataset_meta["max_item_id"])
        all_item_ids: List[int] = list(dataset_meta["all_item_ids"])

        embedding_module = LocalEmbeddingModule(
            num_items=num_items,
            item_embedding_dim=hc.d_model,
        )
        input_features_preproc = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
            max_sequence_len=hc.max_seq_len + hc.max_output_len + 1,
            embedding_dim=hc.d_model,
            dropout_rate=hc.dropout,
        )
        output_postproc = L2NormEmbeddingPostprocessor(
            embedding_dim=hc.d_model,
            eps=1e-6,
        )
        similarity_module = DotProductSimilarity()

        self._hstu = HSTU(
            max_sequence_len=hc.max_seq_len + 1,  # +1 for target scatter slot
            max_output_len=hc.max_output_len,
            embedding_dim=hc.d_model,
            num_blocks=hc.n_layers,
            num_heads=hc.num_heads,
            linear_dim=hc.hidden_dim,
            attention_dim=hc.attention_dim,
            normalization=hc.normalization,
            linear_config=hc.linear_config,
            linear_activation="silu",
            linear_dropout_rate=hc.dropout,
            attn_dropout_rate=hc.attn_dropout_rate,
            embedding_module=embedding_module,
            similarity_module=similarity_module,
            input_features_preproc_module=input_features_preproc,
            output_postproc_module=output_postproc,
            enable_relative_attention_bias=hc.use_relative_time_pos_bias,
            verbose=False,
        )

        self._negatives_sampler = LocalNegativesSampler(
            num_items=num_items,
            item_emb=embedding_module._item_emb,  # share parameters with HSTU
            all_item_ids=all_item_ids,
            l2_norm=True,
            l2_norm_eps=1e-6,
        )
        self._ar_loss = SampledSoftmaxLoss(
            num_to_sample=ss.num_negatives,
            softmax_temperature=ss.temperature,
            model=self._hstu,
            activation_checkpoint=False,
        )

        # max_output_length passed to movielens_seq_features_from_row mirrors
        # upstream train.py: gr_output_length (== max_output_len) + 1.
        self._max_output_length: int = hc.max_output_len + 1
        self._num_items: int = num_items

        if device is not None and not meta_device:
            self.to(device)

    # -- Compatibility shims --------------------------------------------------
    @property
    def num_items(self) -> int:
        return self._num_items

    @property
    def hstu(self):
        """Underlying upstream HSTU — pass this to eval helpers."""
        return self._hstu

    @property
    def item_embedding(self) -> nn.Embedding:
        """Back-compat: trainer code that looks for `.item_embedding.weight`."""
        return self._hstu._embedding_module._item_emb

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self._hstu.get_item_embeddings(item_ids)

    # -- Training forward -----------------------------------------------------
    def forward(
        self, batch_dict: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute the sampled-softmax AR loss for the batch.

        Mirrors upstream ``train.py`` lines 308-392: build SequentialFeatures
        from the per-row dict, scatter target id at past_lengths, encode,
        and feed the shifted-by-1 embeddings into ``SampledSoftmaxLoss``.
        """
        device = self.item_embedding.weight.device
        seq_features, target_ids, _target_ratings = self._movielens_seq_features_from_row(
            batch_dict,
            device=device,
            max_output_length=self._max_output_length,
        )

        seq_features.past_ids.scatter_(
            dim=1,
            index=seq_features.past_lengths.view(-1, 1),
            src=target_ids.view(-1, 1),
        )

        input_embeddings = self._hstu.get_item_embeddings(seq_features.past_ids)
        seq_embeddings = self._hstu(
            past_lengths=seq_features.past_lengths,
            past_ids=seq_features.past_ids,
            past_embeddings=input_embeddings,
            past_payloads=seq_features.past_payloads,
        )  # [B, N+max_output_length, D]

        supervision_ids = seq_features.past_ids
        ar_mask = supervision_ids[:, 1:] != 0

        loss, _aux_losses = self._ar_loss(
            lengths=seq_features.past_lengths,
            output_embeddings=seq_embeddings[:, :-1, :],
            supervision_ids=supervision_ids[:, 1:],
            supervision_embeddings=input_embeddings[:, 1:, :],
            supervision_weights=ar_mask.float(),
            negatives_sampler=self._negatives_sampler,
            **seq_features.past_payloads,
        )

        return loss, {"next_item": loss.detach()}
