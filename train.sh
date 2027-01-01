#!/bin/bash
#SBATCH --clusters=srf_gpu_01
#SBATCH --partition=standard-gpu
#SBATCH --exclude=cholgpu01.cpu.stats.ox.ac.uk              # its T4 is several times slower than the A40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00                  # submit_batch.sh sets this per n
#SBATCH --job-name=train                 # submit_batch.sh sets this to e.g. A100
#SBATCH --output=logs/%x_%j.log          # logs/A100_<job id>.log

# Trains one model: one n, one split.
# Normally started by submit_batch.sh. By hand:  sbatch --time=02:00:00 --job-name=A100 train.sh 100 A
# To continue a run that stopped early, on purpose:  RESUME=1 sbatch ... train.sh <n> <A|B>
set -euo pipefail

N=${1:?usage: train.sh <n> <A|B>}
SPLIT=${2:?usage: train.sh <n> <A|B>}
case $SPLIT in
  A) I=0 ;;
  B) I=1 ;;
  *) echo "Split must be A or B, not $SPLIT"; exit 1 ;;
esac

SPLITS=$HOME/data/celeba/splits_seed0
SAVE_ROOT=$HOME/runs/splits_seed0
SEED=$I                                    # training seed: weight init, batch order, training noise
B=$(( N < 512 ? N : 512 ))                # batch size, as run_Unet.py sets it
RUN=$SAVE_ROOT/CelebA32_${N}_32_Adam_${B}_0.0001_index${I}

cd "$HOME/celebAconsistency"
source env.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

# 1. The code must match a commit, so commit.txt says exactly what ran
if ! git diff --quiet HEAD; then
  echo "Uncommitted changes to tracked files. Commit them, then resubmit:"
  git status --short --untracked-files=no
  exit 1
fi

# 2. Inputs and environment must exist
for f in "$SPLITS/${SPLIT}_${N}.pt" "$SPLITS/test.pt" Experiments/checkpoint_steps.txt; do
  [ -f "$f" ] || { echo "Missing file: $f"; exit 1; }
done
[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ] || { echo "Environment missing: run  uv sync --frozen"; exit 1; }

# 3. Never continue an existing run by accident (run_Unet.py resumes silently)
if compgen -G "$RUN/Models/Model_*" > /dev/null && [ "${RESUME:-0}" != 1 ]; then
  echo "$RUN already holds checkpoints."
  echo "To continue it on purpose: RESUME=1 sbatch --time=<hh:mm:ss> --job-name=${SPLIT}${N} train.sh $N $SPLIT"
  exit 1
fi

ARGS=(
  -n "$N" -i "$I" -s 32 -LR 1e-4 -O Adam -W 32 -t -1 -se "$SEED"
  --epochs 5000
  --data-file "$SPLITS/${SPLIT}_${N}.pt"
  --data-test-file "$SPLITS/test.pt"
  --save-steps-file Experiments/checkpoint_steps.txt
  --no-generate
  --save-root "$SAVE_ROOT"
)

# 4. Record what ran (appended, so a resumed run keeps both entries)
mkdir -p "$RUN"
{
  echo "started: $(date -Is)"
  echo "job: ${SLURM_JOB_ID:-none} on $(hostname), GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "commit: $(git rev-parse HEAD) on branch $(git rev-parse --abbrev-ref HEAD)"
  echo "data: ${SPLIT}_${N}.pt sha256 $(sha256sum "$SPLITS/${SPLIT}_${N}.pt" | cut -d' ' -f1)"
  echo "resume: ${RESUME:-0}"
  echo "command: python Experiments/src/Training/run_Unet.py ${ARGS[*]}"
} >> "$RUN/commit.txt"

# 5. Train
uv run --no-sync python Experiments/src/Training/run_Unet.py "${ARGS[@]}"

echo "finished: $(date -Is)" >> "$RUN/commit.txt"
echo "$RUN now holds $(compgen -G "$RUN/Models/Model_*" | wc -l) step checkpoints."
