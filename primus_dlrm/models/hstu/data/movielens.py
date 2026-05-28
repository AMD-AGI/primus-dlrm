"""Canonical preprocessing + DatasetV2 adapter (ml-1m, ml-20m, amzn-books).

Wraps upstream's ``MovielensDataProcessor`` / ``AmazonDataProcessor`` /
``get_reco_dataset`` so the training/eval splits and per-user CSV serialization
match upstream byte-for-byte.

Upstream's preprocessor and ``DatasetV2`` use *relative* paths
(``tmp/<prefix>/...``, ``<prefix>.zip``) anchored at the current working
directory. The Docker container in ``scripts/run_hstu_canonical_eval.sh`` runs
userns-remapped, so the project root is not writable. This adapter ``chdir`` s
into ``data_root`` (which the launcher chmods 0777) for the duration of the
preprocess + dataset construction, then restores CWD. The raw source file lives
under ``data_root/<prefix>/tmp/<name>`` already, so upstream's ``download()``
sees it without needing a re-fetch.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch

from primus_dlrm.models.hstu._bootstrap import ensure_bootstrapped

logger = logging.getLogger(__name__)


# Maps the dataset_name (as used in our YAMLs and as the key in
# get_common_preprocessors) to the upstream preprocessor's prefix attribute
# (which is what determines the tmp/<prefix>/ path layout). They differ for
# amzn-books only (upstream prefix = "amzn_books").
_PREFIX_FOR_DATASET = {
    "ml-1m": "ml-1m",
    "ml-20m": "ml-20m",
    "amzn-books": "amzn_books",
}


@dataclass
class CanonicalMovielens:
    train_dataset: torch.utils.data.Dataset
    eval_dataset: torch.utils.data.Dataset
    max_item_id: int
    all_item_ids: List[int]
    num_unique_items: int
    max_sequence_length: int


@contextmanager
def _pushd(path: Path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _stage_raw_files(data_root: Path, prefix: str) -> None:
    """Symlink ``data_root/<prefix>/*`` into ``./tmp/<prefix>/*`` (relative to
    the current CWD, which the caller has set to ``data_root``).

    Idempotent: skips files that are already in place.
    """
    tmp_dir = Path("tmp") / prefix
    tmp_dir.mkdir(parents=True, exist_ok=True)
    src_dir = data_root / prefix
    if src_dir.is_dir():
        for src in src_dir.iterdir():
            dst = tmp_dir / src.name
            if not dst.exists():
                try:
                    dst.symlink_to(src.resolve())
                except OSError:
                    import shutil
                    shutil.copy2(src, dst)


def prepare_movielens_canonical(
    dataset_name: str,
    data_root: str | os.PathLike,
    max_sequence_length: int,
    chronological: bool = True,
    positional_sampling_ratio: float = 1.0,
) -> CanonicalMovielens:
    """Run upstream preprocessing (idempotent) and return DatasetV2 splits.

    Args:
        dataset_name: ``"ml-1m"``, ``"ml-20m"``, or ``"amzn-books"``.
        data_root: directory holding ``<prefix>/ratings.dat`` (or
            ``ratings.csv`` for ml-20m) and ``<prefix>.zip``. Must be
            writable by the running process (the upstream preprocessor
            writes ``tmp/<prefix>/sasrec_format*.csv`` and
            ``tmp/processed/<prefix>/{movies,users}.csv`` here).
        max_sequence_length: ``N`` for the per-user history padding length;
            DatasetV2 uses ``N+1`` internally so the +1 row holds the target.
        chronological: passed through to ``DatasetV2``. Canonical = True
            (matches upstream train.py:144 ``get_reco_dataset(..., chronological=True)``).
            With ``False``, historical_ids are reverse-chronological, which
            inverts the next-item prediction direction under the causal mask
            and collapses metrics to ~50% of upstream README.
        positional_sampling_ratio: train-time per-position dropout
            (canonical: 1.0).
    """
    ensure_bootstrapped()

    from generative_recommenders.research.data.preprocessor import (
        get_common_preprocessors,
    )
    from generative_recommenders.research.data.reco_dataset import get_reco_dataset

    data_root = Path(data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)

    prefix = _PREFIX_FOR_DATASET.get(dataset_name, dataset_name)

    with _pushd(data_root):
        _stage_raw_files(data_root, prefix)

        dp = get_common_preprocessors()[dataset_name]
        main_csv = Path("tmp") / prefix / "sasrec_format.csv"

        if not main_csv.is_file():
            logger.info(f"Running upstream preprocess_rating() for {dataset_name}")
            dp.preprocess_rating()
        else:
            logger.info(
                f"Reusing existing upstream preprocessed CSV at "
                f"{(data_root / main_csv)} (delete to force re-preprocess)"
            )

        reco = get_reco_dataset(
            dataset_name=dataset_name,
            max_sequence_length=max_sequence_length,
            chronological=chronological,
            positional_sampling_ratio=positional_sampling_ratio,
        )

    return CanonicalMovielens(
        train_dataset=reco.train_dataset,
        eval_dataset=reco.eval_dataset,
        max_item_id=reco.max_item_id,
        all_item_ids=reco.all_item_ids,
        num_unique_items=reco.num_unique_items,
        max_sequence_length=reco.max_sequence_length,
    )
