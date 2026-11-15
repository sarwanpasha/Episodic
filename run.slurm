#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=240000M
#SBATCH -t 08:00:00
#SBATCH -o ./logs/%x_%j.log
set -x
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
hostname; nproc; free -g | head -2
/usr/bin/python3 "$@"
echo RUN_EXIT=$?
