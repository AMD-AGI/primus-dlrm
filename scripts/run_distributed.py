#!/usr/bin/env python3
"""Distributed training entry point, compatible with torchrun.

Usage:
    torchrun --nproc_per_node=8 --nnodes=1 \\
        scripts/run_distributed.py --config configs/dist_onetrans_v6.yaml

    torchrun --nproc_per_node=8 --nnodes=2 --rdzv_backend=c10d \\
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \\
        scripts/run_distributed.py --config configs/dist_onetrans_v6.yaml
"""
import argparse
import logging
import os
import sys
from functools import partial
from pathlib import Path

import math
import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler, Sampler


class LargeDatasetSampler(Sampler):
    """Memory-efficient DistributedSampler for billion-scale datasets.

    PyTorch's stock ``DistributedSampler`` materializes ``list(range(N))``
    which costs 28 bytes per element in CPython. For 4B+ samples that's
    >100 GB per rank. This sampler yields indices lazily with O(1) memory.

    Activated automatically by ``setup_real_dataloader`` when
    ``len(dataset) > 100M``; smaller datasets keep using
    ``DistributedSampler``.

    Shuffle path uses ``torch.randint`` (sampling with replacement) rather
    than ``randperm`` to stay O(1). For epoch-scale training on 4B+
    samples this is statistically equivalent (negligible repeat probability
    per epoch). With ``shuffle=False`` it does sequential striding
    ``i*world_size + rank`` for perfectly reproducible per-rank streams.
    """

    def __init__(self, dataset, num_replicas, rank, shuffle=False, seed=0):
        self.dataset_len = len(dataset)
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.num_samples = math.ceil(self.dataset_len / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # Use randint for O(1) memory instead of randperm for O(N)
            for _ in range(self.num_samples):
                yield int(torch.randint(0, self.dataset_len, (1,), generator=g).item())
        else:
            for i in range(self.num_samples):
                idx = (i * self.num_replicas + self.rank) % self.dataset_len
                yield idx

from primus_dlrm.config import Config
from primus_dlrm.data.dataset import (
    DataPaths,
    YambdaEvalDataset,
    YambdaTrainDataset,
    collate_to_dict,
)
from primus_dlrm.data.pipeline_batch import collate_pipeline_batch
from primus_dlrm.data.synthetic import (
    SyntheticDataPipe,
    SyntheticDataset,
    collate_synthetic,
    generate_batch,
)
from primus_dlrm.distributed.setup import (
    barrier,
    cleanup,
    get_local_rank,
    get_rank,
    get_world_size,
    init_distributed,
    is_main_process,
)
from primus_dlrm.distributed.wrapper import wrap_model
from primus_dlrm.evaluation.metrics import evaluate_ranking, evaluate_ranking_peruser
from primus_dlrm.models.dlrm import DLRMBaseline
from primus_dlrm.models.hstu import HSTUTransducer
from primus_dlrm.models.hstu.data import prepare_movielens_canonical
from primus_dlrm.training.dist_trainer import DistributedTrainer
from primus_dlrm.training.runtime import (
    apply_cli_overrides, configure_runtime, log_resolved_config,
)
from primus_dlrm.training.tracer import parse_trace_ranks
from primus_dlrm.models.onetrans import OneTransModel


def build_model(config, device=None, meta_device=False, dataset_meta=None):
    """Build a model from config.

    ``dataset_meta`` is an optional dict supplying canonical-data quantities
    (``max_item_id``, ``all_item_ids``) that the HSTU wrapper needs from the
    upstream preprocessor and that can't be derived from config alone.
    """
    if config.model.model_type == "onetrans":
        return OneTransModel(
            config=config, device=device, meta_device=meta_device,
        )
    elif config.model.model_type == "dlrm":
        return DLRMBaseline(
            config=config, device=device, meta_device=meta_device,
        )
    elif config.model.model_type == "hstu":
        return HSTUTransducer(
            config=config, device=device, meta_device=meta_device,
            dataset_meta=dataset_meta,
        )
    else:
        raise ValueError(f"Invalid model type: {config.model.model_type}")

_rank = os.environ.get("RANK", "?")
logging.basicConfig(
    level=logging.INFO,
    format=f"%(asctime)s %(levelname)s [rank {_rank}][pid %(process)d] %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)


class _InfiniteDataLoader:
    """Wraps a DataLoader to restart automatically when exhausted."""

    def __init__(self, loader):
        self.loader = loader
        self.sampler = loader.sampler

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        while True:
            yield from self.loader


def _setup_synthetic(config, world_size, rank, pipeline):
    """Build dataset and dataloader for synthetic data."""
    syn = config.data.synthetic
    mc = config.model
    fc = config.feature

    if is_main_process():
        n_tables = len(mc.embedding_tables)
        n_feats = len(fc.scalar_features) + sum(
            len(f) for f in fc.sequence_groups.values()
        )
        n_dense = len(fc.dense_features)
        table_summary = ", ".join(
            f"{t.name}={t.num_embeddings}" for t in mc.embedding_tables
        )
        logger.info(
            f"Synthetic data: {n_tables} tables, {n_feats} sparse features, "
            f"{n_dense} dense features, {syn.num_samples} samples "
            f"({table_summary})"
        )

    per_gpu_batch = config.train.batch_size // world_size

    if syn.num_prebatched > 0:
        if is_main_process():
            logger.info(f"Using SyntheticDataPipe: {syn.num_prebatched} pre-generated batches")
        pipe = SyntheticDataPipe(
            config, per_gpu_batch,
            num_prebatched=syn.num_prebatched,
            seed=syn.seed + rank,
            label_positive_rate=syn.label_positive_rate,
            sparse_id_min=syn.sparse_id_min,
            sparse_id_max=syn.sparse_id_max,
            sparse_len_min=syn.sparse_len_min,
            sparse_len_max=syn.sparse_len_max,
        )
        if pipeline:
            from primus_dlrm.data.pipeline_batch import build_kjt, PipelineBatch

            class _PipelinedDataPipe:
                def __init__(self, pipe, config):
                    self.pipe = pipe
                    self.config = config
                    self.sampler = None
                def __iter__(self):
                    for batch_dict in self.pipe:
                        kjt = build_kjt(batch_dict, self.config)
                        clean = {k: v for k, v in batch_dict.items()
                                 if not k.endswith("__lengths")}
                        yield PipelineBatch(tensors=clean, unpooled_kjt=kjt)
                def __len__(self):
                    return 10_000_000

            loader = _PipelinedDataPipe(pipe, config)
        else:
            loader = pipe
        return None, loader

    dataset = SyntheticDataset(config)
    shuffle = config.train.shuffle and not dataset._infinite
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank,
        shuffle=shuffle,
    )
    if pipeline:
        collate_fn = partial(collate_pipeline_batch, config=config)
    else:
        collate_fn = collate_synthetic

    loader = DataLoader(
        dataset,
        batch_size=per_gpu_batch,
        sampler=sampler,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
        persistent_workers=config.data.num_workers > 0,
    )

    if dataset._infinite:
        loader = _InfiniteDataLoader(loader)

    return None, loader


def _setup_sequential(config, world_size, rank):
    """Build dataset + dataloader for sequential (HSTU canonical) mode.

    Uses upstream's preprocessing + DatasetV2 directly (via the Primus
    adapter in primus_dlrm.models.hstu.data). The dataset object returned in
    slot 0 carries `num_items` / `all_item_ids` for downstream wiring.

    Returns (canonical_bundle, train_loader, eval_dataset). eval_dataset may
    be None if this rank is not main.
    """
    sd = config.data.sequential
    per_gpu_batch = config.train.batch_size // world_size

    canonical = prepare_movielens_canonical(
        dataset_name=sd.dataset_name,
        data_root=sd.data_path,
        max_sequence_length=sd.max_sequence_length,
    )
    train_ds = canonical.train_dataset
    sampler = DistributedSampler(
        train_ds, num_replicas=world_size, rank=rank,
        shuffle=config.train.shuffle,
    )
    loader = DataLoader(
        train_ds,
        batch_size=per_gpu_batch,
        sampler=sampler,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
        persistent_workers=config.data.num_workers > 0,
    )

    eval_ds = canonical.eval_dataset if is_main_process() else None
    return canonical, loader, eval_ds


def _make_full_vocab_eval_fn(canonical, eval_dataset, config):
    """Return an eval_fn(model, device) -> metrics dict for HSTU full-vocab ranking.

    Wraps upstream's ``get_eval_state`` + ``eval_metrics_v2_from_tensors``
    over the vendored ``DatasetV2`` eval split.
    """
    from primus_dlrm.models.hstu._bootstrap import ensure_bootstrapped
    ensure_bootstrapped()
    from generative_recommenders.research.data.eval import (
        eval_metrics_v2_from_tensors, get_eval_state,
    )
    from generative_recommenders.research.indexing.utils import get_top_k_module
    from generative_recommenders.research.modeling.sequential.features import (
        movielens_seq_features_from_row,
    )

    sd = config.data.sequential
    eval_batch = max(1, config.train.batch_size // 4)

    def _eval(model, device):
        loader = DataLoader(
            eval_dataset,
            batch_size=eval_batch,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
        )
        inner = model.module if hasattr(model, "module") else model
        upstream_hstu = inner.hstu
        eval_state = get_eval_state(
            model=upstream_hstu,
            all_item_ids=canonical.all_item_ids,
            negatives_sampler=inner._negatives_sampler,
            top_k_module_fn=lambda item_embeddings, item_ids: get_top_k_module(
                top_k_method="MIPSBruteForceTopK",
                model=upstream_hstu,
                item_embeddings=item_embeddings,
                item_ids=item_ids,
            ),
            device=device,
        )
        sums: dict[str, float] = {}
        count = 0
        max_output_length = config.model.hstu.max_output_len + 1
        # Upstream emits lowercase keys (hr@K / ndcg@K / mrr). Remap to the
        # uppercase keys the comparator (scripts/compare_hstu_metrics.py) and
        # the trainer log line consume. The 6 metrics tracked vs the
        # generative-recommenders README are HR/NDCG @ 10/50/200.
        WANTED_KEYS = {
            "hr@10": "HR@10", "hr@50": "HR@50", "hr@200": "HR@200",
            "ndcg@10": "NDCG@10", "ndcg@50": "NDCG@50", "ndcg@200": "NDCG@200",
            "mrr": "MRR",
        }
        for batch in loader:
            seq_features, target_ids, target_ratings = movielens_seq_features_from_row(
                batch, device=device, max_output_length=max_output_length,
            )
            metrics = eval_metrics_v2_from_tensors(
                eval_state,
                upstream_hstu,
                seq_features,
                target_ids=target_ids,
                target_ratings=target_ratings,
            )
            count += int(target_ids.size(0))
            for k, v in metrics.items():
                if k not in WANTED_KEYS or v.numel() == 0:
                    continue
                sums[WANTED_KEYS[k]] = sums.get(WANTED_KEYS[k], 0.0) + float(
                    v.float().sum().item()
                )
        out = {k: (s / max(count, 1)) for k, s in sums.items()}
        out["num_users"] = count
        return out

    return _eval


def _setup_real_data(config, paths, world_size, rank, pipeline):
    """Build dataset and dataloader for real Yambda data."""
    import time as _time
    _t0 = _time.time()
    if is_main_process():
        logger.info("Stage: loading training dataset...")
    dataset = YambdaTrainDataset(config, paths)
    logger.info(f"Stage: rank {rank} dataset loaded in {_time.time() - _t0:.1f}s")

    per_gpu_batch = config.train.batch_size // world_size
    if len(dataset) > 100_000_000:
        logger.info(
            f"Using LargeDatasetSampler for {len(dataset):,} samples "
            f"(avoids {len(dataset) * 28 / 1e9:.0f} GB per-rank allocation)"
        )
        sampler = LargeDatasetSampler(
            dataset, num_replicas=world_size, rank=rank,
            shuffle=config.train.shuffle, seed=config.train.seed,
        )
    else:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank,
            shuffle=config.train.shuffle,
        )
    if pipeline:
        collate_fn = partial(collate_pipeline_batch, config=config)
    else:
        collate_fn = collate_to_dict
    loader = DataLoader(
        dataset,
        batch_size=per_gpu_batch,
        sampler=sampler,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
        persistent_workers=config.data.num_workers > 0,
    )
    return dataset, loader


def main():
    parser = argparse.ArgumentParser(description="Distributed DLRM training")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--data-root", default=None,
        help="Root directory for raw/processed/cache subdirs. Overrides "
             "config.data.data_dir (default: from config, typically 'data'). "
             "Subdirs are derived by convention: shared_metadata/, "
             "processed[_<size>]/, cache[_<size>]/.",
    )
    parser.add_argument("--dense-strategy", default="ddp", choices=["ddp", "fsdp", "dmp"])
    parser.add_argument("--embedding-sharding", default="auto",
                        choices=["auto", "table_wise", "row_wise", "data_parallel", "column_wise"],
                        help="Embedding sharding strategy for DMP mode")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--run-name", default="dist_run")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip eval after training (run eval separately)")
    parser.add_argument("--trace", action="store_true",
                        help="Dump per-step phase trace to <run>/trace.jsonl")
    parser.add_argument("--trace-steps", type=str, default="",
                        help="Comma-separated steps to capture traces (e.g. '500,1000'). "
                             "Each step gets its own trace file.")
    parser.add_argument("--trace-warmup", type=int, default=5)
    parser.add_argument("--trace-active", type=int, default=10)
    parser.add_argument(
        "--trace-ranks", type=str, default="0",
        help="Which global ranks should capture traces. "
             "Accepts a comma-separated list (e.g. '0,3,5') or 'all'. "
             "Default '0' preserves the legacy rank-0-only behavior. "
             "Each rank writes trace_step{step}_rank{rank}.json.",
    )
    parser.add_argument("--pipeline", action="store_true",
                        help="Use TorchRec TrainPipelineSparseDist (3-stage, DMP only)")
    parser.add_argument("--attention-impl", default=None,
                        choices=["sdpa", "fav2", "fav4", "turbo"],
                        help="Override config.train.attention_impl")
    args = parser.parse_args()

    init_distributed()
    rank = get_rank()
    world_size = get_world_size()
    local_rank = get_local_rank()
    device = torch.device(f"cuda:{local_rank}")

    config = Config.load(args.config)
    apply_cli_overrides(config, args)
    configure_runtime(config.train)
    log_resolved_config(config, source_path=args.config)
    torch.manual_seed(config.train.seed + rank)

    paths = DataPaths.from_config(config.data, data_root=args.data_root)
    run_dir = Path(args.results_dir) / args.run_name
    if is_main_process():
        log_dir = run_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / "train.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(fh)

    use_synthetic = config.data.synthetic.enabled
    use_sequential = config.data.format == "sequential"
    use_dmp = args.dense_strategy == "dmp"
    # Multi-GPU DMP needs meta device so the planner can materialize shards.
    # Single-GPU DMP builds directly on GPU (no sharding needed).
    use_meta = use_dmp and world_size > 1
    build_device = torch.device("cpu") if use_meta else device

    seq_eval_dataset = None
    seq_canonical = None
    if use_sequential:
        seq_canonical, train_loader, seq_eval_dataset = _setup_sequential(
            config, world_size, rank,
        )
        train_dataset = seq_canonical.train_dataset
        # Inject the *actual* item-vocab size from the upstream preprocessor
        # (ML-1M expected_max_item_id == 3952; ML-20M == 131262). The
        # embedding table is sized to max_item_id + 1 so id 0 (padding) and
        # all real ids fit.
        from primus_dlrm.config import EmbeddingTableConfig
        if not config.model.embedding_tables:
            config.model.embedding_tables = [
                EmbeddingTableConfig(
                    name="item",
                    features=["past_ids"],
                    num_embeddings=seq_canonical.max_item_id + 1,
                    embedding_dim=config.model.hstu.d_model,
                )
            ]
    elif use_synthetic:
        train_dataset, train_loader = _setup_synthetic(
            config, world_size, rank, args.pipeline,
        )
    else:
        train_dataset, train_loader = _setup_real_data(
            config, paths, world_size, rank, args.pipeline,
        )

    # Model
    if is_main_process():
        logger.info("Building model...")

    dataset_meta = None
    if use_sequential and seq_canonical is not None:
        dataset_meta = {
            "max_item_id": seq_canonical.max_item_id,
            "all_item_ids": list(seq_canonical.all_item_ids),
        }
    model = build_model(
        config=config,
        device=build_device,
        meta_device=use_meta,
        dataset_meta=dataset_meta,
    )

    if use_dmp:
        num_params = sum(
            p.numel() for p in model.parameters() if not p.is_meta
        )
    else:
        num_params = sum(p.numel() for p in model.parameters())
    if is_main_process():
        strategy_label = args.dense_strategy
        if use_dmp:
            strategy_label = f"dmp(emb={args.embedding_sharding})"
        logger.info(f"Model: {num_params:,} params (dense), wrapping with {strategy_label} "
                    f"for {world_size} GPUs...")

    logger.info(f"Calling wrap_model with {config.distributed.dense_strategy} on rank {rank}")
    model = wrap_model(model, device, config)
    logger.info(f"Model wrapped with {config.distributed.dense_strategy} on rank {rank}")

    inner = model.module if hasattr(model, "module") else model
    if hasattr(inner, "apply_compile") and config.train.torch_compile:
        logger.info(f"Applying torch.compile (backend={config.train.torch_compile_backend})...")
        inner.apply_compile()
        logger.info("torch.compile applied successfully")

    # Eval function (rank 0 only, unless skipped; always skipped for synthetic)
    eval_fn = None
    if not args.skip_eval and not use_synthetic and is_main_process():
        if use_sequential:
            eval_fn = _make_full_vocab_eval_fn(seq_canonical, seq_eval_dataset, config)
        else:
            eval_dataset = YambdaEvalDataset(config, paths)
            pop = eval_dataset.item_popularity
            candidate_items = np.argsort(-pop)[:5000]

            active_tasks = [
                k for k, v in config.train.loss_weights.items() if v > 0
            ]
            eval_task = active_tasks[0] if active_tasks else "task0"

            def _eval(m, dev):
                rg = evaluate_ranking(
                    m, eval_dataset, dev, candidate_item_ids=candidate_items,
                    ks=[10, 50, 100], task=eval_task,
                )
                rp = evaluate_ranking_peruser(
                    m, eval_dataset, dev, ks=[10, 50, 100],
                    task=eval_task, top_n=100,
                )
                return {"global": rg, "peruser": rp}

            eval_fn = _eval

    barrier()

    # Train
    config.train.checkpoint_dir = str(run_dir)
    trainer = DistributedTrainer(
        model=model,
        train_loader=train_loader,
        config=config,
        device=device,
        eval_fn=eval_fn,
        max_steps=args.max_steps,
        log_interval=args.log_interval,
        trace=args.trace,
        trace_steps=[int(s) for s in args.trace_steps.split(",") if s.strip()] or None,
        trace_warmup=args.trace_warmup,
        trace_active=args.trace_active,
        trace_ranks=parse_trace_ranks(args.trace_ranks),
    )
    if args.pipeline and not use_dmp:
        raise ValueError("--pipeline requires --dense-strategy dmp")
    trainer.train(pipeline=args.pipeline)

    cleanup()
    if is_main_process():
        logger.info("Training complete.")


if __name__ == "__main__":
    main()
