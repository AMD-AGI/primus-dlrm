"""HSTU canonical reimplementation — model, loss, data, eval.

Reimplemented from the published HSTU paper math (no upstream code vendored).
A per-layer oracle in ``_canonical_ref`` is used only by the L1 unit test.
"""
from primus_dlrm.models.hstu.losses import SampledSoftmaxLoss
from primus_dlrm.models.hstu.position_encoder import (
    RelativeBucketedTimeAndPositionBasedBias,
)
from primus_dlrm.models.hstu.stu import STULayer, STUStack
from primus_dlrm.models.hstu.transducer import HSTUTransducer

__all__ = [
    "HSTUTransducer",
    "RelativeBucketedTimeAndPositionBasedBias",
    "STULayer",
    "STUStack",
    "SampledSoftmaxLoss",
]
