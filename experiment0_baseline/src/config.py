"""Paths and YAML loaders for experiment0."""
import re
from pathlib import Path

import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = EXP_DIR / "configs"
OUT_DIR = EXP_DIR / "outputs"
RAW_DIR = OUT_DIR / "raw"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"

TOY_RUNGS = (0, 1, 2, 3)        # every toy rung that is run and saved (evaluation_protocol.md §2.3)
GATED_RUNGS = (0, 1, 2)         # the backbone check's pass criteria (§2.7); toy rung 3 is drawn, not gated
APPENDIX_RUNGS = (1, 2, 3)      # the per-(model, toy rung) context figures (§2.6); toy rung 0 is saved, not drawn
PAPER_RUNGS = (2, 3)            # the 2x4 paper figures (§2.6), one per toy rung


def _load(name):
    with open(CONFIG_DIR / name) as fh:
        return yaml.safe_load(fh)


def protocol():
    return _load("protocol.yaml")


def toy_function():
    return _load("toy_function.yaml")


def toy_rung(k):
    return _load(f"toy_rung{k}.yaml")


def methods():
    return _load("methods.yaml")


def heatmap():
    return _load("heatmap.yaml")


def write_toy_seed(seed):
    """Record the curated seed in toy_function.yaml, editing only the `toy_seed:` line (comments survive)."""
    path = CONFIG_DIR / "toy_function.yaml"
    text = path.read_text()
    new, k = re.subn(r"(?m)^toy_seed:\s*null\b", f"toy_seed: {int(seed)}", text)
    assert k == 1, "toy_function.yaml has no `toy_seed: null` line: the seed is already frozen"
    path.write_text(new)


def toy_raw_path(method, rung_k, n):
    return RAW_DIR / "toy" / method / f"rung{rung_k}_n{n}.parquet"


def toy_extras_path(method, rung_k, n):
    return RAW_DIR / "toy" / method / f"rung{rung_k}_n{n}_extras.npz"


def heatmap_raw_path(method, toy_i, n_strip, sigma_strip):
    return RAW_DIR / "heatmap" / method / f"toy{toy_i:02d}_n{n_strip}_sigma{sigma_strip:g}.parquet"


def heatmap_extras_path(method, toy_i, n_strip, sigma_strip):
    return RAW_DIR / "heatmap" / method / f"toy{toy_i:02d}_n{n_strip}_sigma{sigma_strip:g}_extras.npz"
