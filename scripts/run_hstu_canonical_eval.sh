#!/usr/bin/env bash
# Submit a SLURM job that runs the full HSTU canonical bring-up:
#   1) L1 layer-equivalence pytest (CPU; verifies our STULayer == oracle ref math).
#   2) ML-1M smoke run (--max-steps 5) to verify the wiring runs end-to-end.
#   3) ML-1M full canonical training (101 epochs, single GPU, eval every 5 epochs).
#   4) Compare final HR@10 / HR@50 / NDCG@10 against upstream-reported numbers:
#        ML-1M reported:  HR@10=0.3097, HR@50=0.5754, NDCG@10=0.1720
#
# Submit:
#   bash scripts/run_hstu_canonical_eval.sh [--ml20m]
#   (with --ml20m: also runs the ML-20M canonical config after ML-1M.
#    ML-20M reported: HR@10=0.3273, HR@50=0.5889, NDCG@10=0.1895)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RUN_NAME="hstu_canonical_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$PROJECT_DIR/results/$RUN_NAME"
# Same directory as seen from inside the container ($PROJECT_DIR is bind-mounted to /workspace/dlrm).
CTR_RUN_DIR="/workspace/dlrm/results/$RUN_NAME"
ALSO_ML20M=0
PARTITION="${PARTITION:-meta64}"
TIME="${TIME:-06:00:00}"
DOCKER_IMAGE="${DOCKER_IMAGE:-rocm/pyt-megatron-lm-jax-nightly-private:primus_rocm7.2_20260424}"

for arg in "$@"; do
    case "$arg" in
        --ml20m) ALSO_ML20M=1 ;;
        *) echo "Unknown arg: $arg" >&2; exit 2 ;;
    esac
done

mkdir -p "$RUN_DIR"
# Container runs under a remapped uid (userns-remap) — open up the bind-mounted
# results dir so tee/torchrun checkpoints inside the container can write.
chmod 0777 "$RUN_DIR"
# Same reason: the MovieLens downloader writes to data/movielens inside
# /workspace/dlrm; ensure both parents exist and are container-writable.
mkdir -p "$PROJECT_DIR/data/movielens"
chmod 0777 "$PROJECT_DIR/data" "$PROJECT_DIR/data/movielens"
echo "Run dir: $RUN_DIR"

SBATCH_SCRIPT="$RUN_DIR/job.sbatch"
cat > "$SBATCH_SCRIPT" << SBATCH_EOF
#!/usr/bin/env bash
#SBATCH --job-name=hstu_canon
#SBATCH --partition=$PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=$TIME
#SBATCH --output=$RUN_DIR/slurm.out
#SBATCH --error=$RUN_DIR/slurm.err

set -euo pipefail
echo "[host] node=\$(hostname) job=\$SLURM_JOB_ID"
cd "$PROJECT_DIR"

# Stop any leftover containers we ourselves named (won't touch others).
docker rm -f hstu_canon_\$SLURM_JOB_ID 2>/dev/null || true

# Run everything inside one container so pip install and the data download
# are amortized across phases.
docker run --rm --name hstu_canon_\$SLURM_JOB_ID \\
    --network=host --ipc=host \\
    --device=/dev/kfd --device=/dev/dri \\
    --group-add video --privileged \\
    --cap-add=SYS_PTRACE --cap-add=CAP_SYS_ADMIN --cap-add=IPC_LOCK \\
    --security-opt seccomp=unconfined \\
    -v "$PROJECT_DIR":/workspace/dlrm -w /workspace/dlrm \\
    -e PYTHONPATH=/workspace/dlrm \\
    -e HSA_NO_SCRATCH_RECLAIM=1 \\
    -e HIP_VISIBLE_DEVICES=0 \\
    "$DOCKER_IMAGE" \\
    bash -c '
set -eo pipefail
echo "[ctr] python=\$(python3 -V)"
pip install --no-cache-dir pytest pyyaml tqdm psutil polars-u64-idx==1.33.1 2>&1 | tail -3

echo
echo "==================== Phase 1: L1 layer-equivalence test ===================="
pytest tests/test_hstu_layer_equivalence.py -xvs 2>&1 | tee "$CTR_RUN_DIR/phase1_l1_test.log"

echo
echo "==================== Phase 2: ML-1M smoke run (5 steps) ===================="
torchrun --standalone --nproc_per_node=1 scripts/run_distributed.py \\
    --config configs/hstu_ml1m_canonical.yaml \\
    --max-steps 5 \\
    --run-name ml1m_smoke \\
    --results-dir "$CTR_RUN_DIR" \\
    --log-interval 1 \\
    --skip-eval 2>&1 | tee "$CTR_RUN_DIR/phase2_ml1m_smoke.log"

echo
echo "==================== Phase 3: ML-1M full canonical (101 epochs) ===================="
torchrun --standalone --nproc_per_node=1 scripts/run_distributed.py \\
    --config configs/hstu_ml1m_canonical.yaml \\
    --run-name ml1m_full \\
    --results-dir "$CTR_RUN_DIR" \\
    --log-interval 50 2>&1 | tee "$CTR_RUN_DIR/phase3_ml1m_full.log"

echo
echo "==================== Phase 4: ML-1M metric comparison vs upstream ===================="
python3 scripts/compare_hstu_metrics.py \\
    --log "$CTR_RUN_DIR/phase3_ml1m_full.log" \\
    --dataset ml-1m 2>&1 | tee "$CTR_RUN_DIR/phase4_ml1m_compare.log" || true

if [ "$ALSO_ML20M" = "1" ]; then
    echo
    echo "==================== Phase 5: ML-20M full canonical (101 epochs) ===================="
    torchrun --standalone --nproc_per_node=1 scripts/run_distributed.py \\
        --config configs/hstu_ml20m_canonical.yaml \\
        --run-name ml20m_full \\
        --results-dir "$CTR_RUN_DIR" \\
        --log-interval 200 2>&1 | tee "$CTR_RUN_DIR/phase5_ml20m_full.log"

    echo
    echo "==================== Phase 6: ML-20M metric comparison vs upstream ===================="
    python3 scripts/compare_hstu_metrics.py \\
        --log "$CTR_RUN_DIR/phase5_ml20m_full.log" \\
        --dataset ml-20m 2>&1 | tee "$CTR_RUN_DIR/phase6_ml20m_compare.log" || true
fi

echo
echo "==================== Done ===================="
'
SBATCH_EOF

chmod +x "$SBATCH_SCRIPT"
echo "Generated sbatch script: $SBATCH_SCRIPT"
echo "---"
JOB_ID=$(sbatch "$SBATCH_SCRIPT" | awk '{print $4}')
echo "Submitted Slurm job: $JOB_ID"
echo "  Monitor: tail -f $RUN_DIR/slurm.out"
echo "  Cancel:  scancel $JOB_ID"
echo "$JOB_ID" > "$RUN_DIR/job_id"
