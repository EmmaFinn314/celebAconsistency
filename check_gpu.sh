#!/bin/bash
#SBATCH --clusters=srf_gpu_01
#SBATCH --partition=gaussgpu01-debug,swangpu24-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=check_gpu_%j.log
cd ~/celebAconsistency
source env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "env: $UV_PROJECT_ENVIRONMENT | node: $(hostname)"
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
