#!/bin/bash
#SBATCH --job-name=PFL_Rerun
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --output=matrix_output.txt
#SBATCH --error=matrix_error.txt

# Phase 1 re-run: 408 runs over 4 datasets (102 each). Re-submitting resumes where it stopped.
# To run one dataset per job instead, replace "all" with polypgen / fed_isic2019 / hyperkvasir / bloodmnist.
source /home/rahulr/PL_PolypGen/PLenv/bin/activate
cd /home/rahulr/PL_PolypGen/
python3 run_matrix.py --dataset all --gpu_id=0 --global_epoch=20 --local_epoch=5 --batch_size=32 --lr=0.01
python3 analyze_results.py --out_dir outputs --out analysis
