#!/bin/bash
# T2 generator gate (evaluation_protocol.md §3, §11): probe-strip toys, truth near sigma = 0, cell values; model-free.
# Also writes outputs/tables/heatmap_toys.csv and the toy-function figures in outputs/figures/heatmap/toy_functions/.
#   sbatch experiment0_baseline/scripts/00d_validate_heatmap.sh        # before 02_heatmap.sh
#SBATCH --job-name=ev_00d_validate_heatmap
#SBATCH --partition=short
#SBATCH --time=00:20:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/private/home/ajaras/iLTM-bio/UQ_project/experiment0_baseline/outputs/logs/00d_validate_heatmap_%j.out
#SBATCH --error=/private/home/ajaras/iLTM-bio/UQ_project/experiment0_baseline/outputs/logs/00d_validate_heatmap_%j.err

eval "$(conda shell.bash hook)"
conda activate uq-iltm-bio
export LD_LIBRARY_PATH="/private/groups/ioannidislab/ajaras/conda_envs/uq-iltm-bio/lib:$LD_LIBRARY_PATH"
export PYTHONHASHSEED=0
cd /private/home/ajaras/iLTM-bio/UQ_project
python experiment0_baseline/scripts/00d_validate_heatmap.py "$@"
