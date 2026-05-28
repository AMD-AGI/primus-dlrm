"""Bootstrap the vendored ``generative_recommenders`` tree.

Adds ``primus_dlrm/models/hstu/`` to ``sys.path`` so the vendored package's
internal absolute imports (``from generative_recommenders.research.X import
Y``) resolve. Without this, the tree would only be reachable as
``primus_dlrm.models.hstu.generative_recommenders.*`` and every internal
import in upstream would fail.

``fbgemm-gpu`` is a hard requirement (installed by
``scripts/launch_slurm_docker.sh`` inside the container, or manually per
``requirements.txt`` step 1); no polyfill is provided. Importing this module
verifies the requirement and gives a clear error otherwise.

Idempotent across multiple calls.
"""
from __future__ import annotations

import os
import sys

_DONE = False


def ensure_bootstrapped() -> None:
    global _DONE
    if _DONE:
        return

    hstu_dir = os.path.dirname(os.path.abspath(__file__))
    if hstu_dir not in sys.path:
        sys.path.insert(0, hstu_dir)

    try:
        import fbgemm_gpu  # noqa: F401  (registers torch.ops.fbgemm.*)
    except (ImportError, OSError) as exc:
        # OSError catches ABI-mismatch loads (e.g. a wheel built against a
        # different torch CUDA caching allocator symbol set) — surface it as a
        # build/install error rather than a deep dlopen traceback.
        raise ImportError(
            "fbgemm-gpu is required for HSTU canonical training but failed "
            f"to load ({type(exc).__name__}: {exc}). The launcher in "
            "scripts/run_hstu_canonical_eval.sh builds it from source against "
            "the container's torch — make sure that step ran. For manual "
            "installs see requirements.txt."
        ) from exc

    _DONE = True
