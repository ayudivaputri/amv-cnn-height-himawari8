#!/bin/bash
#SBATCH -J tunesel
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 32
#SBATCH -t 24:00:00
#SBATCH -o logs/08_tune_select.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 08_tune_select.py
