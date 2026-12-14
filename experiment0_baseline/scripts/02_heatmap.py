"""T2 error heatmap (evaluation_protocol.md §3): fit a model on every probe-strip cell of the toys, then draw the heatmaps.

    python 02_heatmap.py --method hgp [--toys 0 1 ...] [--rows 0 1 ...] [--overwrite] [--no-figures]
    python 02_heatmap.py --method tabud --checkpoint bestA                      # or bestB, bestA_p1, bestB_p1
    python 02_heatmap.py --method tabud --checkpoint PATH_A [PATH_E] [--pair ID] --tag NAME
    python 02_heatmap.py --figures-only [--tabud TAG ...] [--paper-tabud TAG]

Run 00d_validate_heatmap first (the generator gate; it also draws the toy-function figures).

1. Fits every cell (strip context points x strip noise s.d., configs/heatmap.yaml) of the selected toys: by default
   all n_toys toys, the same for every model. One parquet per
   (method id, toy, cell) in outputs/raw/heatmap/<method id>/, reused on re-runs unless --overwrite (and refused,
   as in 01_toy, when the TabUD checkpoints changed). TabUD method ids and --checkpoint work as in 01_toy.py.
   In a SLURM array job without --toys / --rows, array index k fits ONE cell: toy k // 25, noise row (k // 5) % 5,
   strip count k % 5 (for the 5 x 5 grid), e.g. --array=0-499 for the GP's 20 toys (one NUTS fit per task).
2. Writes outputs/tables/heatmap_<method id>_fits.csv (one row per toy and cell: fit time, sigma clip rate,
   convergence diagnostics where the method has them) and prints the number of cells done.
3. Figures (skipped in array jobs and with --no-figures; run a final --figures-only), for every method id with T2
   outputs: outputs/tables/heatmap_<method id>.csv (the cell values and means) and
   outputs/figures/heatmap/<method id>.png (its Â and Ê heatmaps side by side); the appendix figure, all models in
   one figure, one row per model in the order GP, Dec-ICL, KumoL-Epi, TabUD (models with outputs only):
   outputs/figures/heatmap/all_models.png and .pdf; and the paper figure, one row of the four Ê panels (a model
   without outputs is drawn as an empty "(pending)" panel): outputs/figures/heatmap/paper_E.png and .pdf. The
   printed values are unclipped; the colour saturates at ± clip_log2. TabUD is named "TabUD", with its checkpoint
   tag in the caption. Cells without outputs are grey; a cell missing some toys says so in the caption. --tabud TAG
   picks the TabUD id(s) of the all-models figure; --paper-tabud TAG the TabUD id of the paper figure (default: the
   first TabUD id with outputs; the final model once it is chosen).
Non-zero exit on any failed fit.
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

import config
import evaluate
import figures
import heatmap as hm

DIAG_KEYS = ("rhat_max", "divergences", "rhat_flag", "m_g_mean")


def fit_all(method, units, overwrite, mcfg, proto, hcfg, tcfg):
    """units: [(toy, i_s, i_n)] cells to fit, in order."""
    failed, toys = [], {}
    for t, i_s, i_n in units:
        toy = toys.setdefault(t, hm.make_toy(t, proto, hcfg, tcfg))
        cell = toy.cell(i_n, i_s)
        try:
            evaluate.run_heatmap_cell(method, cell, overwrite=overwrite, mcfg=mcfg)
        except Exception:
            print(f"FAIL {method} heatmap toy{t:02d} n_strip={cell.n_strip} sigma_strip={cell.sigma_strip:g}\n"
                  f"{traceback.format_exc()}", flush=True)
            failed.append((t, cell.n_strip, cell.sigma_strip))
    return failed


def fits_table(method):
    raw = evaluate.load_heatmap(method)
    if raw.empty:
        return
    rows = []
    for (t, n, s), d in raw.groupby(["toy", "n_strip", "sigma_strip"]):
        row = {"toy": int(t), "n_strip": int(n), "sigma_strip": float(s), "n_context": int(d.n_context.iloc[0]),
               "fit_seconds": d.fit_seconds.iloc[0], "sigma_clip_rate": d.sigma_clip_rate.iloc[0]}
        with np.load(config.heatmap_extras_path(method, int(t), int(n), float(s))) as z:
            row.update({key: z[key].item() for key in DIAG_KEYS if key in z.files})
        rows.append(row)
    table = pd.DataFrame(rows)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = config.TABLE_DIR / f"heatmap_{method}_fits.csv"
    table.to_csv(out, index=False)
    flagged = int(table["rhat_flag"].sum()) if "rhat_flag" in table else 0
    print(f"{method}: {len(table)} cells done over {table.toy.nunique()} toys; fit time median "
          f"{table.fit_seconds.median():.1f}s, max {table.fit_seconds.max():.1f}s"
          + (f"; {flagged} fits with R-hat above the flag" if "rhat_flag" in table else ""))
    if "model_signature" in raw:
        sigs = sorted(s for s in raw.model_signature.unique() if s)
        if len(sigs) > 1:
            print(f"WARNING: {method}'s saved outputs come from {len(sigs)} different checkpoint states")
        for s in sigs:
            print(f"checkpoints: {s}")
    print(f"table: {out}")


def draw(hcfg, tabud_tags=None, paper_tabud=None):
    """Every model's heatmap figure and table, the all-models figure and the paper figure. tabud_tags: the TabUD ids
    of the all-models figure (default: every TabUD id with outputs); paper_tabud: the TabUD tag of the paper figure
    (default: the first TabUD id with outputs). The per-model figures cover every method id."""
    ids = figures.order_methods(evaluate.heatmap_method_ids())
    if not ids:
        print("no T2 outputs to draw")
        return
    all_cells, cells_by_method = {}, {}
    for m in ids:
        cells = hm.cell_values(evaluate.load_heatmap(m), hcfg)
        all_cells[m] = cells
        config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
        tab = config.TABLE_DIR / f"heatmap_{m}.csv"
        cells.to_csv(tab, index=False)
        out = config.FIG_DIR / "heatmap" / f"{m}.png"
        figures.heatmap_model(cells, hcfg, m, out)
        print(f"figure: {out}; table: {tab}")
        if tabud_tags is None or figures.tabud_tag(m) is None or figures.tabud_tag(m) in tabud_tags:
            cells_by_method[m] = cells
    out = config.FIG_DIR / "heatmap" / "all_models.png"
    figures.heatmap_all(cells_by_method, hcfg, out)
    print(f"figure: {out} (+ .pdf)")
    tabud_ids = [m for m in ids if figures.tabud_tag(m)]
    tabud_id = f"tabud_{paper_tabud}" if paper_tabud else (tabud_ids[0] if tabud_ids else "tabud_final")
    out = config.FIG_DIR / "heatmap" / "paper_E.png"
    figures.heatmap_paper(all_cells, hcfg, out, tabud_id)
    pending = [m for m, _ in figures.paper_columns(tabud_id) if m not in all_cells]
    print(f"figure: {out} (+ .pdf){'; pending: ' + str(pending) if pending else ''}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=evaluate.TOY_FAMILIES)
    p.add_argument("--checkpoint", nargs="+", metavar="KEY_OR_PATH",
                   help="TabUD: bestA | bestB | bestA_p1 | bestB_p1, or one or two checkpoint files")
    p.add_argument("--pair", default=None, help="TabUD stage file (final.pt / latest.pt) of an A job: the head pair")
    p.add_argument("--tag", default=None, help="TabUD: names the outputs (tabud_<tag>); required with paths")
    p.add_argument("--toys", type=int, nargs="+", default=None, help="toy indices (default: all of the method's)")
    p.add_argument("--rows", type=int, nargs="+", default=None, help="noise-row indices (default: all)")
    p.add_argument("--overwrite", action="store_true", help="refit even if outputs exist")
    p.add_argument("--figures-only", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--tabud", nargs="+", default=None, metavar="TAG",
                   help="figures: the TabUD ids (tabud_<TAG>) of the all-models figure (default: all)")
    p.add_argument("--paper-tabud", default=None, metavar="TAG",
                   help="figures: the TabUD id (tabud_<TAG>) of the paper figure (default: the first with outputs)")
    args = p.parse_args()
    proto, hcfg, tcfg = config.protocol(), config.heatmap(), config.toy_function()
    is_array = "SLURM_ARRAY_TASK_ID" in os.environ
    n_rows = len(hcfg["strip_sigma"])

    failed = []
    if not args.figures_only:
        assert args.method, "--method is required unless --figures-only"
        if args.method == "tabud":
            assert args.checkpoint, "--method tabud needs --checkpoint (bestA, bestB, bestA_p1, bestB_p1, or paths)"
            method, mcfg = evaluate.tabud_method(args.checkpoint, args.pair, args.tag)
        else:
            assert not (args.checkpoint or args.pair or args.tag), "--checkpoint / --pair / --tag are TabUD's"
            method, mcfg = args.method, None
        n_toys = hcfg["n_toys"]
        n_cols = len(hcfg["strip_n"])
        if is_array and args.toys is None and args.rows is None:
            k = int(os.environ["SLURM_ARRAY_TASK_ID"])
            units = [(k // (n_rows * n_cols), (k // n_cols) % n_rows, k % n_cols)]
        else:
            toys = list(range(n_toys)) if args.toys is None else args.toys
            rows = list(range(n_rows)) if args.rows is None else args.rows
            units = [(t, i_s, i_n) for t in toys for i_s in rows for i_n in range(n_cols)]
        assert all(0 <= t < n_toys for t, _, _ in units), f"{method} runs on toys 0..{n_toys - 1}"
        assert all(0 <= i_s < n_rows for _, i_s, _ in units), f"noise rows are 0..{n_rows - 1}"
        print(f"{method}: {len(units)} cells, toys {sorted({t for t, _, _ in units})}", flush=True)
        failed = fit_all(method, units, args.overwrite, mcfg, proto, hcfg, tcfg)
        fits_table(method)
    if args.figures_only or not (args.no_figures or is_array):
        draw(hcfg, args.tabud, args.paper_tabud)
    if failed:
        print(f"{len(failed)} FAILED fits (toy, n_strip, sigma_strip): {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
