"""Primus-side wrappers around upstream ``generative_recommenders`` HSTU.

Two implementations are exposed via the ``model.hstu.implementation`` config
field:

- ``research`` (default) — paper-style pure PyTorch implementation under
  ``generative_recommenders.research.modeling.sequential.hstu.HSTU``. Requires
  the ``fbgemm-gpu`` wheel (installed automatically by the AMD launcher).
- ``modules`` — production-style implementation that requires Triton + custom
  HSTU CUDA kernels. Lazily imported only when selected; raises a clear error
  on builds that lack the kernels (ROCm).

Both wrappers present the same Primus surface to the trainer:
``forward(batch_dict) -> (loss, task_losses)``.
"""
from __future__ import annotations

from typing import Any


def build_transducer(
    config: Any,
    device: Any = None,
    meta_device: bool = False,
    dataset_meta: Any = None,
):
    """Dispatch on ``config.model.hstu.implementation`` and return a wrapper."""
    impl = getattr(config.model.hstu, "implementation", "research")
    if impl == "research":
        from .research_wrapper import HSTUResearchTransducer
        return HSTUResearchTransducer(
            config=config, device=device, meta_device=meta_device,
            dataset_meta=dataset_meta,
        )
    if impl == "modules":
        from .modules_wrapper import HSTUModulesTransducer
        return HSTUModulesTransducer(
            config=config, device=device, meta_device=meta_device,
            dataset_meta=dataset_meta,
        )
    raise ValueError(
        f"Unknown hstu.implementation={impl!r}; expected 'research' or 'modules'."
    )


__all__ = ["build_transducer"]
