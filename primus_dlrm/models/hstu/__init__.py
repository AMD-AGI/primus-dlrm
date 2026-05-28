"""HSTU canonical reimplementation.

Directory layout mirrors meta-recsys/generative-recommenders for apples-to-apples
comparison and future development:

  primus_dlrm/models/hstu/
    research/
      modeling/sequential/
        hstu.py                          # STULayer, STUStack, HSTUTransducer,
                                         # RelativeBucketedTimeAndPositionBasedBias
        input_features_preprocessors.py  # LearnablePositionalEmbeddingInputFeaturesPreprocessor
        output_postprocessors.py         # L2NormEmbeddingPostprocessor
        autoregressive_losses.py         # SampledSoftmaxLoss
      data/
        movielens.py                     # MovieLensSequentialDataset
        reco_dataset.py                  # collate_sequential_train/eval
        eval.py                          # evaluate_batch_full_vocab, RankingMetricSums
    ops/pytorch/
      pt_hstu_attention.py               # reference attention math (oracle for L1 test)

Reimplemented from the published HSTU paper math; no upstream code vendored.
"""
from primus_dlrm.models.hstu.research.modeling.sequential.autoregressive_losses import (
    SampledSoftmaxLoss,
)
from primus_dlrm.models.hstu.research.modeling.sequential.hstu import (
    HSTUTransducer,
    RelativeBucketedTimeAndPositionBasedBias,
    STULayer,
    STUStack,
)

__all__ = [
    "HSTUTransducer",
    "RelativeBucketedTimeAndPositionBasedBias",
    "STULayer",
    "STUStack",
    "SampledSoftmaxLoss",
]
