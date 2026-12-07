#!/bin/bash
#SBATCH -J ablat
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 16
#SBATCH -t 12:00:00
#SBATCH -o logs/13_height_ablation.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 13_height_ablation.py
