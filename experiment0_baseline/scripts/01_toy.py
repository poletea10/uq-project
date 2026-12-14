"""T1 toy set (evaluation_protocol.md §2): fit a model on toy rungs 0-3 at every n, then draw the figures.

    python 01_toy.py --method hgp [--rungs 0 1 2 3] [--n ...] [--overwrite] [--no-figures]
    python 01_toy.py --method tabud --checkpoint bestA                       # or bestB, bestA_p1, bestB_p1
    python 01_toy.py --method tabud --checkpoint PATH_A [PATH_E] [--pair ID] --tag NAME
    python 01_toy.py --figures-only
    python 01_toy.py --paper-figure [--rung 2 3] [--paper-tabud bestA] [--paper-n 1024] [--allow-missing]

TabUD checkpoints (adapters/tabud.py, WHICH CHECKPOINTS): bestA / bestB = that arm's best checkpoints on WP2's
validation bank so far, by unweighted val MSE (the p = 0 cell), and bestA_p1 / bestB_p1 by weighted val MSE (the
p = 1 cell), searched in every run under tabud.paths.RUNS_ROOT (A: best Â and best Ê_dir heads, possibly from
different head pairs; B: the best configuration as a whole). Or explicit checkpoint files under RUNS_ROOT: two A
best files (_A.pt, _E.pt), one B best file, or a stage file with --pair; --tag then names them. Each choice is its
own method id, tabud_<tag> (tabud_bestA, tabud_bestA_p1, tabud_<NAME>, ...), with its own outputs and figures.

1. Fits every selected (toy rung, n): one parquet per (method id, rung, n) in outputs/raw/toy/<method id>/, reused
   on re-runs unless --overwrite. Reuse is refused (error) when the checkpoints the method loads now differ from
   those of the saved outputs, e.g. after a new best checkpoint: rerun with --overwrite. In a SLURM array job with
   no --rungs, the array index is the toy rung.
2. Writes outputs/tables/toy_<method id>_diagnostics.csv (fit time, sigma clip rate, and the method's
   convergence diagnostics where it has them) and prints it, with the checkpoints used.
3. Draws one 3x4 context figure per (T1 method id, toy rung 1-3) to outputs/figures/toy/rung{k}_<method id>.png,
   for every T1 method id that has outputs, so that the row limits are shared across models within a rung. Toy
   rung 0 is run and saved but not drawn (§2.6). Array jobs skip this step; run a final --figures-only once every
   rung is done.
4. --paper-figure: the 2x4 paper figure (§2.6) of each --rung (default: toy rungs 2 and 3) at --paper-n, from saved
   outputs only (never fits), to outputs/figures/toy/paper_rung{k}_n{n}_tabud_<tag>.png and .pdf, with the TabUD
   column taken from tabud_<--paper-tabud> (the final model once it is chosen). Needs outputs of hgp, decicl,
   kumol_epi and that TabUD id at that (rung, n); exits non-zero listing the missing ones, unless --allow-missing,
   which draws each missing column empty and titled "<name> (pending)".
   Alone (no --method, no --figures-only) it draws only this figure; with --figures-only it also redraws the
   per-(model, rung) figures.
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
import toy

DIAG_KEYS = ("rhat_max", "divergences", "rhat_flag", "m_g_mean")


def fit_all(method, rungs, ns, overwrite, mcfg):
    failed = []
    for k in rungs:
        for n in ns:
            try:
                evaluate.run_toy(method, k, n, overwrite=overwrite, mcfg=mcfg)
            except Exception:
                print(f"FAIL {method} toy rung{k} n={n}\n{traceback.format_exc()}", flush=True)
                failed.append((k, n))
    return failed


def diagnostics(method):
    raw = evaluate.load_toy(method)
    if raw.empty:
        return
    rows = []
    for (k, n), d in raw.groupby(["rung", "n"]):
        row = {"rung": int(k), "n": int(n), "fit_seconds": d.fit_seconds.iloc[0],
               "sigma_clip_rate": d.sigma_clip_rate.iloc[0]}
        with np.load(config.toy_extras_path(method, int(k), int(n))) as z:
            row.update({key: z[key].item() for key in DIAG_KEYS if key in z.files})
        rows.append(row)
    table = pd.DataFrame(rows)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = config.TABLE_DIR / f"toy_{method}_diagnostics.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if "model_signature" in raw:
        sigs = sorted(s for s in raw.model_signature.unique() if s)
        if len(sigs) > 1:
            print(f"WARNING: {method}'s saved outputs come from {len(sigs)} different checkpoint states")
        for s in sigs:
            print(f"checkpoints: {s}")
    print(f"table: {out}")


def draw(proto, rungs):
    ids = evaluate.toy_method_ids()
    for k in (k for k in rungs if k in config.APPENDIX_RUNGS):
        frames = {m: evaluate.load_toy(m, [k]) for m in ids}
        frames = {m: d for m, d in frames.items() if not d.empty}
        if not frames:
            continue
        task = toy.load_task(k, proto)
        lims = figures.rung_limits(task, frames, "t1", proto)
        for m, d in frames.items():
            out = config.FIG_DIR / "toy" / f"rung{k}_{m}.png"
            figures.context(task, d, f"toy rung {k}: {figures.display_name(m)}", out, proto, lims[m], mode="t1",
                            method=m, caption=figures.tabud_caption([m]))
            print(f"figure: {out}")


def draw_paper(proto, k, n, tabud_tag, allow_missing):
    """Returns the list of missing models (empty when the figure was drawn complete)."""
    tabud_id = f"tabud_{tabud_tag}"
    columns = figures.paper_columns(tabud_id)
    frames = {m: evaluate.load_toy(m, [k]) for m, _ in columns}
    missing = [m for m, d in frames.items() if d.empty or d[d["n"] == n].empty]
    if missing and not allow_missing:
        print(f"paper figure: no saved outputs at toy rung {k}, n={n} for {missing} "
              f"(pass --allow-missing to draw them as pending)")
        return missing
    out = config.FIG_DIR / "toy" / f"paper_rung{k}_n{n}_{tabud_id}.png"
    figures.paper(toy.load_task(k, proto), frames, n, out, proto, columns)
    print(f"figure: {out} (+ .pdf){'; pending: ' + str(missing) if missing else ''}")
    return []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=evaluate.TOY_FAMILIES)
    p.add_argument("--checkpoint", nargs="+", metavar="KEY_OR_PATH",
                   help="TabUD: bestA | bestB | bestA_p1 | bestB_p1, or one or two checkpoint files")
    p.add_argument("--pair", default=None, help="TabUD stage file (final.pt / latest.pt) of an A job: the head pair")
    p.add_argument("--tag", default=None, help="TabUD: names the outputs (tabud_<tag>); required with paths")
    p.add_argument("--rungs", type=int, nargs="+", default=None)
    p.add_argument("--n", type=int, nargs="+", default=None, help="context sizes (default: protocol n_grid)")
    p.add_argument("--overwrite", action="store_true", help="refit even if outputs exist")
    p.add_argument("--figures-only", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--paper-figure", action="store_true", help="draw the 2x4 paper figures from saved outputs")
    p.add_argument("--paper-tabud", default="bestA",
                   help="tag of the paper figure's TabUD column (tabud_<tag>); the final model once it is chosen")
    p.add_argument("--rung", type=int, nargs="+", choices=config.PAPER_RUNGS, default=list(config.PAPER_RUNGS),
                   help="paper figure: toy rung(s) to draw")
    p.add_argument("--paper-n", type=int, default=1024)
    p.add_argument("--allow-missing", action="store_true", help="paper figure: draw missing models as pending")
    args = p.parse_args()
    proto = config.protocol()
    is_array = "SLURM_ARRAY_TASK_ID" in os.environ
    if args.rungs is not None:
        rungs = args.rungs
    elif is_array and not args.figures_only:
        rungs = [int(os.environ["SLURM_ARRAY_TASK_ID"])]
    else:
        rungs = list(config.TOY_RUNGS)
    ns = args.n or proto["n_grid"]

    failed, missing = [], []
    paper_only = args.paper_figure and not args.method and not args.figures_only
    if not (args.figures_only or paper_only):
        assert args.method, "--method is required unless --figures-only or --paper-figure"
        if args.method == "tabud":
            assert args.checkpoint, "--method tabud needs --checkpoint (bestA, bestB, bestA_p1, bestB_p1, or paths)"
            method, mcfg = evaluate.tabud_method(args.checkpoint, args.pair, args.tag)
        else:
            assert not (args.checkpoint or args.pair or args.tag), "--checkpoint / --pair / --tag are TabUD's"
            method, mcfg = args.method, None
        failed = fit_all(method, rungs, ns, args.overwrite, mcfg)
        diagnostics(method)
    if args.figures_only or not (paper_only or args.no_figures or is_array):
        draw(proto, rungs)
    if args.paper_figure:
        for k in args.rung:
            missing += draw_paper(proto, k, args.paper_n, args.paper_tabud, args.allow_missing)
    if failed:
        print(f"{len(failed)} FAILED fits (rung, n): {failed}")
    if failed or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
