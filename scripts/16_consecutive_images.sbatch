#!/bin/bash
#SBATCH -J xslots
#SBATCH -p cpu
#SBATCH --qos cu_hpc
#SBATCH -c 16
#SBATCH -t 6:00:00
#SBATCH -o logs/16_consecutive_images.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the scripts/ folder
python -u 16_consecutive_images.py Nanmadol2022 2022-09-19 0010,0020,0030,0040,0050,0100,0110,0120,0130,0140
