#!/bin/bash
# T2 error heatmap (evaluation_protocol.md §3). Run 00d_validate_heatmap.sh first.
#   sbatch --array=0-499 experiment0_baseline/scripts/02_heatmap.sh --method hgp
#        heteroscedastic GP: one task per cell of the 20 toys, all at once (one NUTS fit each, its 2 chains in
#        parallel; contexts of 64-1,152 rows, up to ~50 min per fit); a finished cell is skipped, so the same command
#        resubmits only what failed or timed out
#   sbatch experiment0_baseline/scripts/02_heatmap.sh --method tabud --checkpoint bestA
#        TabUD, all 20 toys x 25 cells in one job (one checkpoint state for every cell; CPU is enough: about 1 s
#        per cell); --checkpoint PATH_A PATH_E --tag NAME for any other checkpoint files
#   sbatch -p short -t 00:30:00 experiment0_baseline/scripts/02_heatmap.sh --figures-only [--tabud TAG] [--paper-tabud TAG]
#        every model's heatmaps + the all-models figure (appendix) + paper_E (the four Ê panels), after the fits
#SBATCH --job-name=ev_02_heatmap
#SBATCH --partition=medium
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=/private/home/ajaras/iLTM-bio/UQ_project/experiment0_baseline/outputs/logs/02_heatmap_%A_%a.out
#SBATCH --error=/private/home/ajaras/iLTM-bio/UQ_project/experiment0_baseline/outputs/logs/02_heatmap_%A_%a.err

eval "$(conda shell.bash hook)"
conda activate uq-iltm-bio
export LD_LIBRARY_PATH="/private/groups/ioannidislab/ajaras/conda_envs/uq-iltm-bio/lib:$LD_LIBRARY_PATH"
export PYTHONHASHSEED=0
export TMPDIR=/tmp
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_force_host_platform_device_count=2"   # HGP: one numpyro chain per host device
export PYTENSOR_FLAGS="compiledir=/tmp/pytensor_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
cd /private/home/ajaras/iLTM-bio/UQ_project
python experiment0_baseline/scripts/02_heatmap.py "$@"
