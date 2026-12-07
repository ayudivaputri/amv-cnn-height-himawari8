#!/bin/bash
#SBATCH -J hsdconv
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o logs/01_convert_hsd_2021.txt
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate sat
export OMP_NUM_THREADS=8 DASK_NUM_WORKERS=8
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 01_convert_hsd_2021.py
