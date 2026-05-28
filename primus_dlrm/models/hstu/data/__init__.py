"""Primus-side data adapters for HSTU canonical training.

Reuses upstream's preprocessing + ``DatasetV2`` so train/eval splits and
per-user serialization are byte-identical to ``generative_recommenders``.
"""
from __future__ import annotations

from .movielens import prepare_movielens_canonical

__all__ = ["prepare_movielens_canonical"]
