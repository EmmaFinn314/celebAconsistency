#!/bin/bash
#SBATCH --clusters=srf_gpu_01
#SBATCH --partition=gaussgpu01-debug,swangpu24-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=smoke_%j.log
set -e
cd ~/celebAconsistency
source env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

SPLITS=~/data/celeba/splits_seed0
OUT=/scratch/fast/$USER/smoke
rm -rf "$OUT"    # start fresh: the code resumes from any checkpoint it finds

uv run --no-sync python Experiments/src/Training/run_Unet.py \
  -n 100 -i 0 -s 32 -LR 1e-4 -O Adam -W 32 -t -1 \
  --epochs 30 \
  --data-file $SPLITS/A_100.pt --data-test-file $SPLITS/test.pt \
  --save-steps-file Experiments/checkpoint_steps.txt \
  --no-generate --save-root "$OUT"

echo "=== Models ==="; ls "$OUT"/*/Models
echo "=== val_losses.csv ==="; cat "$OUT"/*/val_losses.csv