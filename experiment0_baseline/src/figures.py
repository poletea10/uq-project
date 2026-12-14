"""T1 and T2 figures (evaluation_protocol.md §2.6, §2.7, §3.4).

Context figure: 3 rows x one column per n, one figure per (model, toy rung); drawn for toy rungs 1-3 (§2.6;
toy rung 0 is run and saved but not drawn) and, by the backbone check, for every rung.
  row 1: context points; true mean with true 90 % band mean ± 1.645 sigma; forecast median and 90 % band
         (5 %-95 % quantiles of q_m).
  row 2 (mode "t1"):       realized A (blue), A_hat (red) and total e(q_m) (black, dashed).        linear
        (mode "backbone"): realized A, realized expected score A + E(q), total e(q).             linear
  row 3 (mode "t1"):       realized E(q_m) (blue) and E_hat (red), with a legend naming the model's
                           estimator (e(q_m) - Â for the GP, Dec-ICL and KumoL-Epi, the Ê_dir head for TabUD).
                                                                            log, floor sigma_floor/sqrt(pi)
        (mode "backbone"): realized E(q).
Shading (ToyTask.shaded_regions): the sparse strip (purple) on toy rungs 0-2, the noise strip (orange) on toy
rung 2, the hole and both extrapolation bands (purple) on toy rung 3. Rug of the context x on rows 2-3; sigma clip
rate in a corner of row 2. Row 1 uses the fixed fig_y_lim of toy_function.yaml (wide forecast bands are clipped);
rows 2-3 limits come from rung_limits(), shared by the figures of all T1 models of one toy rung.

Paper figure (§2.6): 2 rows x 4 columns (heteroscedastic GP, Dec-ICL, KumoL-Epi labelled "EpICL", one TabUD method
id) at one (toy rung, n): row 1 as above; row 2 every uncertainty curve on one linear axis (realized A black solid,
Â red, e(q_m) black dotted, realized E(q_m) blue dashed, Ê blue solid). Each row's limits are shared across columns.

Toy-function figure (00_curate_toy): f with f_base and f_gap, and each rung's true mean and n_max context.

T2 (§3.4): per model, the Â and Ê heatmaps side by side (heatmap_model); all models in one figure, one row per
model (heatmap_all, appendix); one row of the four Ê panels (heatmap_paper, paper). Signed colour: red = too high,
white = right, blue = too low; the value printed in each cell.
T2 toy figures (probe_toy): each toy's f, background context and empty probe strip (red), with the queries.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import entropy as en

Z90 = 1.6448536269514722
TRUTH_C, EST_C, TOTAL_C, SCORE_C = "tab:blue", "tab:red", "k", "tab:green"
NOISE_C, SPARSE_C = "tab:orange", "tab:purple"
NAMES = {"hgp": "Heteroscedastic GP", "decicl": "Dec-ICL", "kumol_epi": "KumoL-Epi", "tabiclv2": "TabICLv2"}
PAPER_NAMES = dict(NAMES, kumol_epi="EpICL")   # the paper figure labels KumoL-Epi with the name the reader knows


ROW_ORDER = ("hgp", "decicl", "kumol_epi", "tabud")   # model order in the multi-model figures (§3.4)


def display_name(method):
    """Figure name of a method id: "TabUD" for every tabud_<tag> (the tag goes in the caption, tabud_caption)."""
    if method.startswith("tabud_"):
        return "TabUD"
    return NAMES.get(method, method)


def tabud_tag(method):
    """The checkpoint tag of a TabUD method id (tabud_<tag>), else None."""
    return method[len("tabud_"):] if method.startswith("tabud_") else None


def tabud_caption(methods):
    """Caption naming the TabUD checkpoint(s) among the method ids, or "" if there is none."""
    tags = [tabud_tag(m) for m in methods if tabud_tag(m)]
    return f"TabUD checkpoint: {', '.join(tags)}" if tags else ""


def order_methods(methods):
    """Method ids in ROW_ORDER (GP, Dec-ICL, KumoL-Epi, TabUD), TabUD ids by tag."""
    fam = lambda m: "tabud" if m.startswith("tabud_") else m
    return sorted(methods, key=lambda m: (ROW_ORDER.index(fam(m)) if fam(m) in ROW_ORDER else len(ROW_ORDER), m))


def _caption_below(fig, text):
    """A caption line at the bottom of a tight_layout figure."""
    if text:
        fig.text(0.5, 0.005, text, ha="center", va="bottom", fontsize=8, color="0.3")


def e_hat_label(method):
    """Row-3 legend entry naming the model's epistemic estimator (§2.6)."""
    return "Ê_dir head" if method.startswith("tabud_") else "Ê = e(q_m) − Â"


def paper_columns(tabud_method):
    """(method id, title) of the four paper-figure columns (§2.6), in ROW_ORDER."""
    return tuple((m, PAPER_NAMES[m]) for m in ROW_ORDER[:-1]) + ((tabud_method, display_name(tabud_method)),)


def _save(fig, path, extra_suffixes=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    for suffix in extra_suffixes:
        fig.savefig(path.with_suffix(suffix))
    plt.close(fig)


def _shade(ax, task):
    """The toy rung's shaded regions (ToyTask.shaded_regions, §2.6)."""
    for interval, kind in task.shaded_regions():
        ax.axvspan(*interval, color=NOISE_C if kind == "noise" else SPARSE_C, alpha=0.08, lw=0)


def _rug(ax, x):
    ax.plot(x, np.zeros_like(x), "|", color="k", ms=6, alpha=0.5, transform=ax.get_xaxis_transform())


def _floor(proto):
    return proto["sigma_floor"] / en.SQRT_PI


def _row_columns(mode):
    """Columns drawn in rows 2 and 3."""
    if mode == "t1":
        return ["A_true", "A_hat", "e_total"], ["E_true", "E_hat"]
    return ["A_true", "score_true", "e_total"], ["E_true"]


def _with_score(d):
    return d.assign(score_true=d.A_true + d.E_true)


def _a_limit(frames, a_cols):
    a_max = np.nanmax(np.concatenate([d[a_cols].to_numpy().ravel() for d in frames]))
    return (0.0, 1.05 * a_max if a_max > 0 else 1.0)


def row_limits(task, frames, mode, proto):
    """Shared y-limits {'y', 'A', 'E'} over the given frames (one per model) of one toy rung."""
    floor = _floor(proto)
    frames = [_with_score(d) for d in frames]
    a_cols, e_cols = _row_columns(mode)
    e_all = np.maximum(np.concatenate([d[e_cols].to_numpy().ravel() for d in frames]), floor)
    return {"y": tuple(task.tcfg["fig_y_lim"]),
            "A": _a_limit(frames, a_cols),
            "E": (np.nanmin(e_all) / 1.5, np.nanmax(e_all) * 1.5)}


def rung_limits(task, frames, mode, proto):
    """{method: y-limits} for the frames {method: rows} of one toy rung (§2.6): every row shared across the
    models."""
    shared = row_limits(task, list(frames.values()), mode, proto)
    return {m: shared for m in frames}


def _column(axes_col, task, dn, n, proto, lims, mode, method=None):
    """Draw one column (rows 1-3) for the raw rows dn of one (model, toy rung, n); dn None draws it empty."""
    floor = _floor(proto)
    top, mid, bot = axes_col
    if dn is not None:
        dn = _with_score(dn).sort_values("x")
        x = _top_row(top, task, dn, n)

        if mode == "t1":
            mid.plot(dn.x, dn.A_true, color=TRUTH_C, lw=1.2, label="realized A")
            mid.plot(dn.x, dn.A_hat, color=EST_C, lw=1.2, label="Â")
            mid.plot(dn.x, dn.e_total, color=TOTAL_C, lw=1.4, ls="--", label="total e(q)")
            bot.plot(dn.x, np.maximum(dn.E_true, floor), color=TRUTH_C, lw=1.2, label="realized E(q_m)")
            bot.plot(dn.x, np.maximum(dn.E_hat, floor), color=EST_C, lw=1.2, label=e_hat_label(method or ""))
        else:
            mid.plot(dn.x, dn.A_true, color=TRUTH_C, lw=1.2, label="realized A")
            mid.plot(dn.x, dn.score_true, color=SCORE_C, lw=1.2, label="realized A + E(q)")
            mid.plot(dn.x, dn.e_total, color=TOTAL_C, lw=1.4, ls="--", label="total e(q)")
            bot.plot(dn.x, np.maximum(dn.E_true, floor), color=TRUTH_C, lw=1.2, label="realized E(q)")
        clip = float(dn.sigma_clip_rate.iloc[0])
        if np.isfinite(clip):
            mid.text(0.98, 0.97, f"σ clip {clip:.1%}", transform=mid.transAxes, ha="right", va="top", fontsize=7)
        for ax in (mid, bot):
            _rug(ax, x)
    top.set_ylim(lims["y"])
    mid.set_ylim(lims["A"])
    bot.set_yscale("log")
    bot.set_ylim(lims["E"])
    for ax in (top, mid, bot):
        _shade(ax, task)
    bot.set_xlabel("x")


def _top_row(top, task, dn, n):
    """Row 1 of a context or paper figure: truth mean and 90 % band, forecast median and 90 % band, context.
    dn: the raw rows of one (model, toy rung, n), sorted by x. Returns the context x (for the rugs)."""
    xs = np.linspace(*task.tcfg["x_range"], 400)
    f_xs, s_xs = task.f(xs), task.sigma(xs)
    x, y = task.context(n)
    top.fill_between(xs, f_xs - Z90 * s_xs, f_xs + Z90 * s_xs, color="0.85", lw=0, label="truth 90%")
    top.plot(xs, f_xs, color="0.4", lw=1.0, label="truth mean")
    top.fill_between(dn.x, dn.q05, dn.q95, color=EST_C, alpha=0.18, lw=0, label="forecast 90%")
    top.plot(dn.x, dn.q50, color=EST_C, lw=1.0, label="forecast median")
    top.scatter(x, y, s=4, c="k", alpha=0.5, lw=0, zorder=3, label="context")
    return x


def _row_labels_and_legends(axes, mode, every_column=()):
    """Legend in the first column that has lines, per row; rows in every_column get one in each column (the
    paper figure's row 3, where each column names its own estimator)."""
    axes[0, 0].set_ylabel("y")
    axes[1, 0].set_ylabel("A" if mode == "t1" else "CRPS entropy / score")
    axes[2, 0].set_ylabel("E")
    for r, loc in enumerate(("best", "upper left", "lower left")):
        for ax in axes[r]:
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=6, loc=loc)
                if r not in every_column:
                    break


def context(task, d, title, path, proto, lims, mode="t1", method=None, caption=""):
    """One context figure. d: raw rows of one (method, toy rung), all n; method: its id (row-3 legend)."""
    ns = sorted(int(n) for n in d.n.unique())
    fig, axes = plt.subplots(3, len(ns), figsize=(3.4 * len(ns), 8.0), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    for c, n in enumerate(ns):
        _column(axes[:, c], task, d[d.n == n], n, proto, lims, mode, method)
        axes[0, c].set_title(f"n={n}", fontsize=9)
    _row_labels_and_legends(axes, mode)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.02 if caption else 0, 1, 1))
    _caption_below(fig, caption)
    _save(fig, path)


PAPER_COLS = ("A_true", "A_hat", "e_total", "E_true", "E_hat")   # row 2 of the paper figure, one linear axis


def _paper_column(top, bot, task, dn, n, method):
    """One paper-figure column (§2.6): row 1 as in the context figure; row 2 every uncertainty curve on one linear
    axis. dn None draws it empty."""
    if dn is not None:
        dn = dn.sort_values("x")
        x = _top_row(top, task, dn, n)
        bot.plot(dn.x, dn.A_true, color="k", lw=1.3, label="realized A")
        bot.plot(dn.x, dn.A_hat, color=EST_C, lw=1.2, label="Â")
        bot.plot(dn.x, dn.e_total, color="k", lw=1.3, ls=":", label="total e(q_m)")
        bot.plot(dn.x, dn.E_true, color=TRUTH_C, lw=1.2, ls="--", label="realized E(q_m)")
        bot.plot(dn.x, dn.E_hat, color=TRUTH_C, lw=1.4, label=e_hat_label(method))
        _rug(bot, x)
    for ax in (top, bot):
        _shade(ax, task)
    bot.set_xlabel("x")


def paper(task, frames, n, path, proto, columns):
    """2x4 paper figure at one (toy rung, n) (§2.6). frames: {method: raw rows of that method and toy rung, or
    None/empty if pending}; columns: paper_columns(<TabUD method id>); a pending column is drawn empty and titled
    "<name> (pending)". Row 1 uses fig_y_lim; row 2's linear limits are shared over the columns that have outputs.
    Saved as path (PNG) and path with a .pdf suffix."""
    at_n = {m: d[d.n == n] for m, d in frames.items()
            if d is not None and not d.empty and not d[d.n == n].empty}
    top_u = max((float(np.nanmax(d[list(PAPER_COLS)].to_numpy())) for d in at_n.values()), default=1.0)
    fig, axes = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 5.8), sharex=True,
                             squeeze=False, gridspec_kw={"height_ratios": [1.2, 1]})
    for c, (m, name) in enumerate(columns):
        _paper_column(axes[0, c], axes[1, c], task, at_n.get(m), n, m)
        axes[0, c].set_title(name if m in at_n else f"{name} (pending)", fontsize=10)
        axes[0, c].set_ylim(task.tcfg["fig_y_lim"])
        axes[1, c].set_ylim(0.0, 1.05 * top_u if top_u > 0 else 1.0)
    axes[0, 0].set_ylabel("y")
    axes[1, 0].set_ylabel("CRPS entropy / divergence")
    for r, loc in ((0, "best"), (1, "upper left")):
        for ax in axes[r]:     # row 1: one legend; row 2: one per column (each names its own estimator)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=6, loc=loc)
                if r == 0:
                    break
    fig.suptitle(f"toy rung {task.rung}, n={n}", fontsize=10)
    caption = tabud_caption([m for m, _ in columns])
    fig.tight_layout(rect=(0, 0.03 if caption else 0, 1, 1))
    _caption_below(fig, caption)
    _save(fig, path, extra_suffixes=(".pdf",))


def _context_counts(task, n_grid):
    """Title text of a toy rung's panel in the toy-function figure: context points in its sparse strip (toy rungs
    0-2) or in its data-free regions (toy rung 3), per n."""
    if task.has_strips:
        a, b = task.tcfg["sparse_strip"]
        inside = (task.x_ctx >= a) & (task.x_ctx <= b)
        what = "context points in the sparse strip"
    else:
        inside = np.zeros(len(task.x_ctx), bool)
        for (lo, hi), _ in task.shaded_regions():
            inside |= (task.x_ctx > lo) & (task.x_ctx < hi)
        what = "context points in the hole and the extrapolation bands"
    return f"{what}: " + ", ".join(f"{int(inside[:n].sum())} at n={n}" for n in n_grid)


def toy_function(tasks, stats, n_grid, path):
    """tasks: {rung: ToyTask} (one toy_seed); stats: curation statistics of f."""
    t0 = next(iter(tasks.values()))
    xs = np.linspace(*t0.tcfg["x_range"], 2001)
    fig, axes = plt.subplots(1 + len(tasks), 1, figsize=(9, 2.6 * (1 + len(tasks))), sharex=True, sharey=True)
    ax = axes[0]
    ax.plot(xs, t0.fn(xs), "k", lw=1.4, label="f")
    ax.plot(xs, t0.fn.base(xs), color="0.5", lw=1.0, ls="--", label="f_base (toy rung 3)")
    ax.plot(xs, t0.fn.gap(xs), color=SPARSE_C, lw=1.0, label="f_gap")
    ax.set_title(f"toy_seed {t0.fn.seed}: max|f| {stats['max_abs_f']:.2f}, sd(f_gap) on sparse strip "
                 f"{stats['gap_sd']:.2f}, range of f on noise strip {stats['noise_strip_range']:.2f}", fontsize=9)
    ax.legend(fontsize=7)
    ax.axvspan(*t0.tcfg["sparse_strip"], color=SPARSE_C, alpha=0.08, lw=0)
    ax.axvspan(*t0.tcfg["noise_strip"], color=NOISE_C, alpha=0.08, lw=0)
    for ax, (k, task) in zip(axes[1:], sorted(tasks.items())):
        x, y = task.context(len(task.x_ctx))
        f_xs, s = task.f(xs), task.sigma(xs)
        ax.fill_between(xs, f_xs - Z90 * s, f_xs + Z90 * s, color="0.85", lw=0)
        ax.plot(xs, f_xs, color="0.4", lw=1.0)
        ax.scatter(x, y, s=3, c="k", alpha=0.5, lw=0)
        ax.set_title(f"toy rung {k}: n={len(x)} context; {_context_counts(task, n_grid)}", fontsize=9)
        _shade(ax, task)
    axes[-1].set_xlabel("x")
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------- T2 error heatmap (§3.4)

HEAT_CMAP = "RdBu_r"       # signed: red = estimate too high, white = right, blue = too low
STRIP_C = "tab:red"        # the probe strip in the toy-function figures


def _heat_text(v):
    if np.isnan(v):
        return "–"
    if np.isinf(v):
        return "+∞" if v > 0 else "−∞"
    return f"{v:+.1f}" if abs(v) >= 10 else f"{v:+.2f}"


def _heat_panel(ax, M, hcfg, title):
    """One heatmap panel: rows = strip noise s.d. (0 at the bottom), columns = strip context points. The colour
    saturates at ± clip_log2; the printed values are the unclipped ones."""
    c = hcfg["clip_log2"]
    cmap = plt.get_cmap(HEAT_CMAP).copy()
    cmap.set_bad("0.85")
    im = ax.imshow(np.ma.masked_invalid(np.clip(M, -c, c)), origin="lower", cmap=cmap, vmin=-c, vmax=c,
                   aspect="auto")
    ax.set_xticks(range(len(hcfg["strip_n"])), [str(n) for n in hcfg["strip_n"]])
    ax.set_yticks(range(len(hcfg["strip_sigma"])), [f"{s:g}" for s in hcfg["strip_sigma"]])
    ax.set_xlabel("context points in the strip")
    ax.set_ylabel("noise s.d. in the strip")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, _heat_text(v), ha="center", va="center", fontsize=8,
                color="white" if not np.isnan(v) and abs(v) > 0.6 * c else "black")
    ax.set_title(title, fontsize=9)
    return im


def _heat_row(axes2, cells, hcfg, method):
    import heatmap as hm
    _heat_panel(axes2[0], hm.value_matrix(cells, hcfg, "value_A"), hcfg, "Â")
    return _heat_panel(axes2[1], hm.value_matrix(cells, hcfg, "value_E"), hcfg, e_hat_label(method))


def _heat_colorbar(fig, im, axes, hcfg):
    cb = fig.colorbar(im, ax=axes, shrink=0.9)
    cb.set_label(f"log2(mean estimate / mean truth); colour saturates at ±{hcfg['clip_log2']:g}\n"
                 "red: too high, white: right, blue: too low", fontsize=8)


def _n_toys_text(cells):
    lo, hi = int(cells.n_toys.min()), int(cells.n_toys.max())
    return f"{hi} toys" if lo == hi else f"{lo}–{hi} toys per cell (missing fits)"


def heatmap_model(cells, hcfg, method, path, subset=""):
    """One model's heatmap figure: Â and Ê panels side by side. cells: heatmap.cell_values of that model;
    subset: an optional note on the toy set, for the caption."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    im = _heat_row(axes, cells, hcfg, method)
    _heat_colorbar(fig, im, axes, hcfg)
    fig.suptitle(f"{display_name(method)}: error heatmap", fontsize=10)
    parts = [f"{_n_toys_text(cells)}{' (' + subset + ')' if subset else ''}, {hcfg['n_query']} queries per toy "
             "and cell", tabud_caption([method])]
    fig.supxlabel("; ".join(p for p in parts if p), fontsize=8, color="0.3")
    _save(fig, path)


def heatmap_all(cells_by_method, hcfg, path, subset=""):
    """The appendix figure: one row per model (Â and Ê panels), in ROW_ORDER (GP, Dec-ICL, KumoL-Epi, TabUD).
    cells_by_method: {method id: cell_values}. Two TabUD ids keep their tags in the row labels."""
    methods = order_methods(cells_by_method)
    n_tabud = sum(1 for m in methods if tabud_tag(m))
    k = len(methods)
    fig, axes = plt.subplots(k, 2, figsize=(10.5, 3.9 * k + 0.3), squeeze=False, constrained_layout=True)
    for r, m in enumerate(methods):
        cells = cells_by_method[m]
        im = _heat_row(axes[r], cells, hcfg, m)
        name = display_name(m) if n_tabud < 2 or not tabud_tag(m) else f"TabUD ({tabud_tag(m)})"
        axes[r, 0].annotate(f"{name}\n({_n_toys_text(cells)})", xy=(-0.32, 0.5), xycoords="axes fraction",
                            ha="right", va="center", fontsize=9, rotation=90)
    _heat_colorbar(fig, im, axes, hcfg)
    parts = [subset, f"{hcfg['n_query']} queries per toy and cell", tabud_caption(methods)]
    fig.supxlabel("; ".join(p for p in parts if p), fontsize=8, color="0.3")
    _save(fig, path, extra_suffixes=(".pdf",))


def heatmap_paper(cells_by_method, hcfg, path, tabud_method):
    """The paper figure (§3.4): one row of four Ê panels (GP, Dec-ICL, KumoL-Epi, TabUD) with a shared colour scale.
    cells_by_method: {method id: cell_values}; tabud_method: the TabUD id of the fourth panel. A model without
    outputs is drawn as an empty panel titled "<name> (pending)"."""
    import heatmap as hm
    columns = paper_columns(tabud_method)
    fig, axes = plt.subplots(1, len(columns), figsize=(4.6 * len(columns), 4.4), squeeze=False,
                             constrained_layout=True)
    blank = np.full((len(hcfg["strip_sigma"]), len(hcfg["strip_n"])), np.nan)
    for c, (m, name) in enumerate(columns):
        cells = cells_by_method.get(m)
        have = cells is not None and len(cells)
        M = hm.value_matrix(cells, hcfg, "value_E") if have else blank
        title = f"{NAMES.get(m, display_name(m))}: {e_hat_label(m)}" if have else f"{NAMES.get(m, display_name(m))} (pending)"
        im = _heat_panel(axes[0, c], M, hcfg, title)
    _heat_colorbar(fig, im, axes, hcfg)
    parts = [f"{hcfg['n_query']} queries per toy and cell", tabud_caption([tabud_method])]
    fig.supxlabel("; ".join(p for p in parts if p), fontsize=8, color="0.3")
    _save(fig, path, extra_suffixes=(".pdf",))


def probe_toy(t, path):
    """One T2 toy (heatmap.ProbeToy): its function f, the background context (with the background noise), and the
    probe strip in red, empty as in the cells with no strip points, with the query positions marked."""
    lo, hi = t.tcfg["x_range"]
    xs = np.linspace(lo, hi, 2001)
    x, y = t.cell(0, 0).context()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    s = t.sigma_bg
    ax.fill_between(xs, t.f(xs) - Z90 * s, t.f(xs) + Z90 * s, color="0.88", lw=0, label="f ± 1.645 σ_bg")
    ax.scatter(x, y, s=2, c="k", alpha=0.35, lw=0, zorder=3, label=f"background context ({len(x)} points)")
    ax.plot(xs, t.f(xs), color="0.25", lw=1.2, label="f (true mean)")
    ax.axvspan(t.a, t.b, color=STRIP_C, alpha=0.15, lw=0, label="probe strip (queries, empty here)")
    ax.plot(t.x_qry, np.zeros_like(t.x_qry), "|", color=STRIP_C, ms=8, transform=ax.get_xaxis_transform())
    ax.set_xlim(lo, hi)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"T2 toy {t.index}: strip [{t.a:.2f}, {t.b:.2f}], {len(t.x_bg)} background points "
                 f"({t.d_bg:.1f} / unit), σ_bg {t.sigma_bg:.3f}", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    _save(fig, path)
