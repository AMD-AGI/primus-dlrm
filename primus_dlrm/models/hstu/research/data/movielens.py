"""MovieLens-1M / MovieLens-20M sequential datasets for HSTU canonical training.

Canonical preprocessing (matches generative-recommenders):
  - Filter users with < 5 interactions.
  - Per user, sort interactions ascending by timestamp.
  - Remap raw item ids to contiguous [1, V]; id 0 is reserved for padding.
  - Train sequences: keep the FULL chronological sequence (including the
    most-recent item). With supervision_ids = past_ids[:, 1:], the last
    valid pair is (newest-1 → newest), so the model is trained to predict
    the same item that eval scores. Upstream achieves this via a scatter
    of target_ids into past_ids at past_lengths; we get the same effect
    naturally by not dropping the held-out item in train mode.
  - Eval: target = most-recent item, history = everything before it.

Each ``__getitem__`` returns a single user record as a dict of Python lists
(varying length). The collate fn (``collate_sequential``) right-pads to
``max_sequence_length`` with 0.

ML-1M ratings.dat format:  user_id::movie_id::rating::timestamp
ML-20M ratings.csv format: userId,movieId,rating,timestamp
"""
from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

_ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
_ML20M_URL = "https://files.grouplens.org/datasets/movielens/ml-20m.zip"


@dataclass
class _UserSeq:
    item_ids: np.ndarray  # int32, contiguous remapped ids in [1, V]
    timestamps: np.ndarray  # int64, seconds


def _ensure_extracted(data_root: Path, dataset_name: str) -> Path:
    import urllib.request
    import zipfile

    data_root.mkdir(parents=True, exist_ok=True)
    if dataset_name == "ml-1m":
        url, zip_name, dir_name = _ML1M_URL, "ml-1m.zip", "ml-1m"
    elif dataset_name == "ml-20m":
        url, zip_name, dir_name = _ML20M_URL, "ml-20m.zip", "ml-20m"
    else:
        raise ValueError(f"Unknown MovieLens variant: {dataset_name}")

    out_dir = data_root / dir_name
    if out_dir.is_dir() and any(out_dir.iterdir()):
        return out_dir

    zip_path = data_root / zip_name
    if not zip_path.is_file():
        logger.info(f"Downloading {url} -> {zip_path}")
        urllib.request.urlretrieve(url, zip_path)
    logger.info(f"Extracting {zip_path} -> {data_root}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_root)
    return out_dir


def _read_ml1m(ratings_path: Path) -> list[tuple[int, int, int]]:
    rows: list[tuple[int, int, int]] = []
    with ratings_path.open() as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) < 4:
                continue
            uid, mid, _r, ts = parts[:4]
            rows.append((int(uid), int(mid), int(ts)))
    return rows


def _read_ml20m(ratings_path: Path) -> list[tuple[int, int, int]]:
    rows: list[tuple[int, int, int]] = []
    with ratings_path.open() as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            uid, mid, _r, ts = row[:4]
            rows.append((int(uid), int(mid), int(float(ts))))
    return rows


def _preprocess(
    rows: list[tuple[int, int, int]], min_interactions: int = 5,
) -> tuple[dict[int, _UserSeq], int]:
    by_user: dict[int, list[tuple[int, int]]] = {}
    for uid, mid, ts in rows:
        by_user.setdefault(uid, []).append((ts, mid))

    by_user = {u: seq for u, seq in by_user.items() if len(seq) >= min_interactions}

    seen_items: set[int] = set()
    for seq in by_user.values():
        for _ts, mid in seq:
            seen_items.add(mid)
    item_remap = {raw: new + 1 for new, raw in enumerate(sorted(seen_items))}
    num_items = len(item_remap)

    out: dict[int, _UserSeq] = {}
    for uid, seq in by_user.items():
        seq.sort(key=lambda x: x[0])
        ts = np.fromiter((s[0] for s in seq), dtype=np.int64, count=len(seq))
        ids = np.fromiter((item_remap[s[1]] for s in seq), dtype=np.int32, count=len(seq))
        out[uid] = _UserSeq(item_ids=ids, timestamps=ts)
    return out, num_items


class MovieLensSequentialDataset(Dataset):
    """Per-user record yielding {past_ids, past_timestamps, target_id, target_timestamp}.

    Modes:
      - "train": history = items[:], supervision = items[1:] (last sup-pair
                 is items[-2] -> items[-1], i.e. the eval target is also
                 a training label — matches upstream's scatter behavior).
      - "eval":  history = items[:-1], target = items[-1].

    The collate truncates to the last ``max_sequence_length`` history positions
    and right-pads with 0.
    """

    def __init__(
        self,
        dataset_name: str,
        data_root: str | os.PathLike,
        max_sequence_length: int,
        split: str = "train",
        min_interactions: int = 5,
    ):
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        if dataset_name not in ("ml-1m", "ml-20m"):
            raise ValueError(f"dataset_name must be 'ml-1m' or 'ml-20m', got {dataset_name!r}")

        self.dataset_name = dataset_name
        self.split = split
        self.max_sequence_length = max_sequence_length

        data_root = Path(data_root)
        ds_dir = _ensure_extracted(data_root, dataset_name)
        if dataset_name == "ml-1m":
            rows = _read_ml1m(ds_dir / "ratings.dat")
        else:
            rows = _read_ml20m(ds_dir / "ratings.csv")

        users, num_items = _preprocess(rows, min_interactions=min_interactions)
        self.num_items = num_items
        self._users: list[_UserSeq] = [users[u] for u in sorted(users.keys())]
        logger.info(
            f"MovieLens {dataset_name} {split}: {len(self._users)} users, "
            f"{num_items} items, max_seq_len={max_sequence_length}"
        )

    def __len__(self) -> int:
        return len(self._users)

    def __getitem__(self, idx: int) -> dict:
        u = self._users[idx]
        ids = u.item_ids
        ts = u.timestamps
        L = self.max_sequence_length

        if self.split == "train":
            # Keep the full sequence including the most-recent item so that
            # supervision_ids = past_ids[:, 1:] yields a (newest-1 -> newest)
            # training pair. Without this we'd never train the "predict the
            # held-out target" pattern that eval scores against.
            ids = ids[-L:]
            ts = ts[-L:]
            return {
                "past_ids": ids.astype(np.int64),
                "past_timestamps": ts.astype(np.int64),
                "target_id": np.int64(0),
                "target_timestamp": np.int64(0),
            }
        else:
            target_id = int(ids[-1])
            target_ts = int(ts[-1])
            hist_ids = ids[:-1][-L:]
            hist_ts = ts[:-1][-L:]
            return {
                "past_ids": hist_ids.astype(np.int64),
                "past_timestamps": hist_ts.astype(np.int64),
                "target_id": np.int64(target_id),
                "target_timestamp": np.int64(target_ts),
            }
