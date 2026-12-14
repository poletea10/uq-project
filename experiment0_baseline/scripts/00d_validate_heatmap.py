"""T2 generator gate (evaluation_protocol.md §3, §11): the probe-strip toys, the truth near sigma = 0, and the cell
values. Model-free (no fit); run it before 02_heatmap.

    python 00d_validate_heatmap.py

Checks (OK/FAIL per case, non-zero exit on any FAIL):
 1. Reproducible: two draws of every toy are bit-identical.
 2. Geometry: the strip lies inside strip_range; n_bg (background points in total) and sigma_bg inside their
    ranges; no background point inside the strip; every strip point inside it; the queries are
    n_query points inside [a + margin, b - margin].
 3. Cells: each cell holds exactly n_strip context points in the strip (the first n of the nested draw) and the
    same background x; background y identical across cells (to 1e-9) where h < 1e-12, i.e. more than ~2.8 from
    the strip; sigma at the queries between the cell's and the background's noise, and equal to the cell's at the
    strip centre.
 4. Truth: A = sigma / sqrt(pi); the excess against a Gaussian truth of small s.d. (the residual noise of the
    sigma = 0 row, 1e-5 to 1e-2) on the shared grid matches the closed form of the same Gaussian mixture, and it
    reaches the point-mass excess as the s.d. goes to 0.
 5. Cell values on synthetic outputs: an estimate 2^k times the truth gives the value k; a_floor enters the
    sigma = 0 row of A only; values are not clipped (only the figures' colour scale is).
Writes outputs/tables/heatmap_toys.csv (one row per toy) and one figure per toy to
outputs/figures/heatmap/toy_functions/toy{t}.png (f, background context, empty probe strip in red, queries).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

import config
import figures
import heatmap as hm
import truth
from forecasts import GaussianMixtureForecast, GridOnly

FAILS = []


def check(name, ok, detail=""):
    print(f"{'OK  ' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def check_toy(t, hcfg, tcfg):
    lo, hi = tcfg["x_range"]
    s_lo, s_hi = hcfg["strip_range"]
    w, m = hcfg["strip_width"], hcfg["query_margin"]
    tag = f"toy {t.index:02d}:"
    t2 = hm.make_toy(t.index)
    same = all(np.array_equal(getattr(t, k), getattr(t2, k)) for k in
               ("theta", "x_bg", "x_strip", "eps_bg", "eps_strip", "x_qry")) and (t.a, t.d_bg) == (t2.a, t2.d_bg)
    check(f"{tag} reproducible", same)
    geo = (s_lo <= t.a and t.b <= s_hi and np.isclose(t.b - t.a, w)
           and hcfg["bg_n"][0] <= len(t.x_bg) <= hcfg["bg_n"][1]
           and hcfg["bg_sigma"][0] <= t.sigma_bg <= hcfg["bg_sigma"][1]
           and np.isclose(t.d_bg, len(t.x_bg) / (hi - lo - w))
           and np.all((t.x_bg < t.a) | (t.x_bg > t.b)) and np.all((t.x_bg >= lo) & (t.x_bg <= hi))
           and np.all((t.x_strip >= t.a) & (t.x_strip <= t.b))
           and len(t.x_qry) == hcfg["n_query"] and np.isclose(t.x_qry[0], t.a + m) and np.isclose(t.x_qry[-1], t.b - m))
    check(f"{tag} geometry", geo, f"(strip [{t.a:.2f}, {t.b:.2f}], n_bg {len(t.x_bg)} ({t.d_bg:.1f} / unit), "
                                  f"sigma_bg {t.sigma_bg:.3f})")

    far = t.h(t.x_bg) < 1e-12                        # h ~ exp(-d / edge_width): more than ~2.8 from the strip
    y_ref = None
    ok_count, ok_bg, ok_sigma = True, True, True
    for c in t.cells():
        x, y = c.context()
        in_strip = (x >= t.a) & (x <= t.b)
        ok_count &= (int(in_strip.sum()) == c.n_strip and len(x) == c.n_context
                     and np.array_equal(x[len(t.x_bg):], t.x_strip[:c.n_strip]))
        ok_bg &= np.array_equal(x[:len(t.x_bg)], t.x_bg)
        if y_ref is None:
            y_ref = y[:len(t.x_bg)]
        else:
            ok_bg &= bool(far.any()) and float(np.max(np.abs(y[:len(t.x_bg)][far] - y_ref[far]))) < 1e-9
        s = c.sigma_qry
        lo_s, hi_s = min(c.sigma_strip, t.sigma_bg), max(c.sigma_strip, t.sigma_bg)
        centre = c.sigma(np.array([(t.a + t.b) / 2]))[0]
        ok_sigma &= (np.all(s >= lo_s - 1e-12) and np.all(s <= hi_s + 1e-12)
                     and abs(centre - c.sigma_strip) <= 1e-4 * max(t.sigma_bg, c.sigma_strip))
    check(f"{tag} cells: strip counts and nesting", ok_count)
    check(f"{tag} cells: shared background x and noise draws", ok_bg)
    check(f"{tag} cells: noise profile at the queries", ok_sigma)


def check_truth(t, proto):
    c = t.cell(len(t.hcfg["strip_n"]) - 1, 0)          # the sigma = 0 row
    s_q = c.sigma_qry
    check("truth: A = sigma / sqrt(pi)", np.allclose(truth.aleatoric(s_q), s_q / np.sqrt(np.pi), rtol=1e-14))
    print(f"     sigma = 0 row, toy {t.index}: residual noise at the queries from {s_q.min():.2e} to {s_q.max():.2e} "
          f"(sigma_bg {t.sigma_bg:.3f})")
    # The excess of a forecast against a Gaussian truth of small s.d. (the residual noise of this row, which the
    # grid path must resolve for quantile forecasts): the grid path against the closed form of the same Gaussian
    # mixture, at s.d. across the residual's range; and the point-mass limit, which differs from a s.d.-sd truth by
    # O(sd) (about 0.56 sd for a forecast centred near the truth), so it is checked on that absolute scale.
    f_q = c.f_qry
    q = len(f_q)
    rng = np.random.default_rng(0)
    mu = f_q[:, None] + rng.normal(0.0, 0.05, (q, 1)) + rng.normal(0.0, 0.03, (q, 20))
    gm = GaussianMixtureForecast(mu, np.full((q, 20), 0.06), np.full(20, 0.05))
    grid = GridOnly(gm)
    for sd in (1e-5, 1e-4, 1e-3, 1e-2):
        exact = gm.excess_vs_normal(f_q, np.full(q, sd), proto)
        got = grid.excess_vs_normal(f_q, np.full(q, sd), proto)
        rel = float(np.max(np.abs(got - exact) / exact))
        check(f"truth: grid excess vs N(f, {sd:g}^2) matches the closed form", rel < 1e-3, f"(max rel {rel:.1e})")
    for name, fc in (("grid", grid), ("closed form", gm)):
        d = np.abs(fc.excess_vs_normal(f_q, np.full(q, 1e-5), proto) - fc.excess_vs_normal(f_q, np.zeros(q), proto))
        check(f"truth: sd -> 0 reaches the point-mass excess ({name})", float(d.max()) < 2e-5,
              f"(max |diff| {d.max():.1e} for sd 1e-5)")


def check_values(hcfg):
    rows = []
    rng = np.random.default_rng(1)
    k = {(i_s, i_n): rng.uniform(-4, 4) for i_s in range(len(hcfg["strip_sigma"]))
         for i_n in range(len(hcfg["strip_n"]))}
    for (i_s, i_n), kk in k.items():
        s = hcfg["strip_sigma"][i_s]
        for toy in range(3):
            A = np.full(4, s / np.sqrt(np.pi)) + 0.001 * toy
            E = rng.uniform(0.01, 0.2, 4)
            rows.append(pd.DataFrame({"toy": toy, "i_s": i_s, "i_n": i_n, "n_strip": hcfg["strip_n"][i_n],
                                      "sigma_strip": s, "A_true": A, "E_true": E, "A_hat": A * 2.0 ** kk,
                                      "E_hat": E * 2.0 ** kk, "sigma_clip_rate": 0.0, "fit_seconds": 1.0}))
    cells = hm.cell_values(pd.concat(rows), hcfg)
    expect = np.array([k[(r.i_s, r.i_n)] for r in cells.itertuples()])
    check("cell values: log2 ratio of means, unclipped beyond the colour scale (E)", np.allclose(cells.value_E, expect)
          and np.abs(cells.value_E).max() > hcfg["clip_log2"])
    nz = cells.sigma_strip > 0
    check("cell values: log2 ratio of means, unclipped (A, sigma > 0 rows)", np.allclose(cells.value_A[nz], expect[nz]))
    z = cells[~nz]
    exp0 = np.log2((z.A_hat + hcfg["a_floor"]) / (z.A_true + hcfg["a_floor"]))
    check("cell values: a_floor in the sigma = 0 row of A only", np.allclose(z.value_A, exp0)
          and not np.allclose(z.value_A, expect[~nz]))
    check("cell values: one row per cell, 3 toys each", len(cells) == len(k) and (cells.n_toys == 3).all())


def main():
    proto, hcfg, tcfg = config.protocol(), config.heatmap(), config.toy_function()
    print(f"grid: strip_n {hcfg['strip_n']} x strip_sigma {hcfg['strip_sigma']}; {hcfg['n_toys']} toys "
          f"(the same for every model)")
    toys = [hm.make_toy(t, proto, hcfg, tcfg) for t in range(hcfg["n_toys"])]
    for t in toys:
        check_toy(t, hcfg, tcfg)
    check_truth(toys[0], proto)
    check_values(hcfg)

    table = hm.toy_table(toys)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = config.TABLE_DIR / "heatmap_toys.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"table: {out}")
    for t in toys:
        path = config.FIG_DIR / "heatmap" / "toy_functions" / f"toy{t.index:02d}.png"
        figures.probe_toy(t, path)
    print(f"figures: {config.FIG_DIR / 'heatmap' / 'toy_functions'} ({len(toys)} toys)")
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
