"""HSTU canonical training, backed by the vendored upstream
``generative_recommenders`` tree under [generative_recommenders/](generative_recommenders/).

Two upstream implementations are exposed via the ``model.hstu.implementation``
config field, dispatched by :func:`build_transducer`:

- ``research`` — pure PyTorch + fbgemm (paper-style; default; ROCm-friendly).
- ``modules``  — Triton + custom HSTU CUDA kernels (production-style; lazy).

The ``HSTUTransducer`` alias preserves the historical import site at
[scripts/run_distributed.py:97](../../../scripts/run_distributed.py#L97).
"""
from primus_dlrm.models.hstu.wrappers import build_transducer

HSTUTransducer = build_transducer

__all__ = ["HSTUTransducer", "build_transducer"]
