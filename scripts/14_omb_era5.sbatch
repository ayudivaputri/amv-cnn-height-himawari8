#!/bin/bash
#SBATCH -J omb
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 8
#SBATCH -t 6:00:00
#SBATCH -o logs/14_omb_era5.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 14_omb_era5.py
