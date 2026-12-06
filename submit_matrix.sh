#!/bin/bash
#SBATCH --job-name=pfl_rerun
#SBATCH --output=logs/matrix_%j.out
#SBATCH --error=logs/matrix_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --partition=gpu

# Usage: sbatch submit_matrix.sh [dataset]   (default: all four datasets, 408 runs)
DATASET="${1:-all}"
mkdir -p logs

echo "=== SLURM Job ID: $SLURM_JOB_ID | Host: $(hostname) | GPU: $CUDA_VISIBLE_DEVICES | Dataset: $DATASET ==="

# Activate your environment, e.g.:
# source /path/to/venv/bin/activate

python3 run_matrix.py \
    --dataset="$DATASET" \
    --gpu_id="${CUDA_VISIBLE_DEVICES:-0}" \
    --global_epoch=20 \
    --local_epoch=5 \
    --batch_size=32 \
    --lr=0.01

python3 analyze_results.py --out_dir outputs --out analysis
echo "=== Done. Per-run results in outputs/, tables in analysis/ ==="
