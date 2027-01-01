#!/bin/bash
# Submits one job per n and split.
#   bash submit_batch.sh 1          batch 1: n = 100, 288, 832, 2402
#   bash submit_batch.sh 2          batch 2: n = 6930, 20000
#   DRY=1 bash submit_batch.sh 1    print the sbatch commands without submitting
set -euo pipefail

BATCH=${1:?usage: bash submit_batch.sh 1|2}
case $BATCH in
  1) SIZES="100 288 832 2402" ;;
  2) SIZES="6930 20000" ;;
  *) echo "Batch must be 1 or 2"; exit 1 ;;
esac

cd "$HOME/celebAconsistency"

# Fail now rather than in every job
if ! git diff --quiet HEAD; then
  echo "Uncommitted changes to tracked files. Commit them first:"
  git status --short --untracked-files=no
  exit 1
fi
mkdir -p logs

for N in $SIZES; do
  # About twice the estimate at 0.331 s per step on an A40
  case $N in
    100|288) T=01:30:00 ;;   # 5,000 steps, about 0.5 h
    832)     T=02:30:00 ;;   # 10,000 steps, about 0.9 h
    2402)    T=05:00:00 ;;   # 25,000 steps, about 2.3 h
    6930)    T=13:00:00 ;;   # 70,000 steps, about 6.4 h
    20000)   T=36:00:00 ;;   # 200,000 steps, about 18.4 h
    *) echo "No time limit set for n = $N"; exit 1 ;;
  esac
  for SPLIT in A B; do
    ${DRY:+echo} sbatch --time=$T --job-name=${SPLIT}${N} train.sh "$N" "$SPLIT"
  done
done
