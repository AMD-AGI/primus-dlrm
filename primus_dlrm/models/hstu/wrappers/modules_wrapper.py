"""Primus wrapper around upstream ``generative_recommenders.modules`` HSTU.

The ``modules/`` path uses Triton + custom HSTU CUDA kernels
(``delta_hstu_mha``, ``hstu_compute_*``, ``hammer.*``) which aren't available
on the ROCm container. This wrapper exists so the dispatcher can offer the
choice via ``implementation: "modules"``, but raises a clear error on
ROCm/CPU rather than crashing with an opaque ImportError deep in upstream.

End-to-end training has not been validated on this path; once the kernels
are ported to ROCm (or run on CUDA), the body below needs to be filled in
analogously to ``research_wrapper.HSTUResearchTransducer.forward``.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from primus_dlrm.models.hstu._bootstrap import ensure_bootstrapped


class HSTUModulesTransducer(nn.Module):
    def __init__(
        self,
        config: Any,
        device: Any = None,
        meta_device: bool = False,
        dataset_meta: Any = None,
    ) -> None:
        super().__init__()
        ensure_bootstrapped()

        try:
            from generative_recommenders.modules.hstu_transducer import (  # noqa: F401
                HSTUTransducer as _UpstreamHSTUTransducer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "hstu.implementation='modules' requires Triton + custom HSTU "
                "CUDA kernels (delta_hstu_mha, hstu_compute_*, hammer.*) which "
                "are not available in this build. Use implementation='research' "
                "on ROCm, or run on a CUDA host with the kernels compiled."
            ) from exc

        # Reaching here means the upstream modules/ tree imported. End-to-end
        # wiring (constructor mapping, forward, AR loss) is a TODO for the
        # CUDA-kernel port and is intentionally not implemented here.
        raise NotImplementedError(
            "hstu.implementation='modules' constructor wiring is not yet "
            "implemented; only the lazy-import gate is in place."
        )

    def forward(
        self, batch_dict: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        raise NotImplementedError
