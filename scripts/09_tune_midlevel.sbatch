#!/bin/bash
#SBATCH -J midlev
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 32
#SBATCH -t 24:00:00
#SBATCH -o logs/09_tune_midlevel.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 09_tune_midlevel.py
