#!/bin/bash
#SBATCH --clusters=srf_cpu_01
#SBATCH --partition=standard-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=prep_%j.log
set -e
RAW=/scratch/fast/$USER/celeba
OUT=$HOME/data/celeba
cd $RAW
unzip -q -n img_align_celeba.zip
echo "images: $(ls img_align_celeba | wc -l) (expect 202599)"
mkdir -p $OUT
cp list_eval_partition.txt list_attr_celeba.txt $OUT/
cd ~/celebAconsistency
source env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
uv run --no-sync python -u Experiments/src/Utils/preprocess_celeba.py --raw-data-path $RAW/img_align_celeba --output-path $OUT
uv run --no-sync python -u Experiments/src/Utils/make_splits.py --data $OUT/CelebA32.pt \
    --partition $OUT/list_eval_partition.txt --out $OUT/splits_seed0 --seed 0
ls -lh $OUT $OUT/splits_seed0
