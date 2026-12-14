"""Where the training (WP1-WP2) reads and writes on the group disk (training_protocol.md §2).

    ROOT         every training output: runs, validation bank, wandb, audits, SLURM logs. Every write goes here.
                 experiment1_uq_heads/outputs is a symlink to it.
"""
from pathlib import Path

ROOT = Path("/private/groups/ioannidislab/UQ_decoupling_exp_new")
RUNS_ROOT = ROOT / "runs"
LOG_DIR = ROOT / "slurm_logs"
