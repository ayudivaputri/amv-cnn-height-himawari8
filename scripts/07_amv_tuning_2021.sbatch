#!/bin/bash
#SBATCH -J tuneamv
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 32
#SBATCH -t 24:00:00
#SBATCH -o logs/07_amv_tuning_2021.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 07_amv_tuning_2021.py
