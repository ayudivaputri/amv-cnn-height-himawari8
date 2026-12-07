#!/bin/bash
#SBATCH -J paper
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 4
#SBATCH -t 6:00:00
#SBATCH -o logs/10_export_validation_data.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 10_export_validation_data.py
