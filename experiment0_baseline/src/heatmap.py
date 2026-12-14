"""T2 error heatmap (evaluation_protocol.md §3): the probe-strip toys, their cells, and the cell values.

Toy t (configs/heatmap.yaml, `hcfg`; function family from toy_function.yaml, `tcfg`):
    f(x)      the toy set's base family Σ_j theta_j b_j(x) (28 bumps, width 0.3, unit prior s.d.), fresh theta,
              no gap part
    strip     [a, b] = [a, a + strip_width], a uniform so that the strip lies inside strip_range
    background  n_bg ~ uniform integer in bg_n (context points in total), sigma_bg ~ logU(bg_sigma);
              the n_bg context x uniform on x_range outside [a, b] (density d_bg = n_bg / (|x_range| - strip_width))
    strip context  one nested uniform draw of max(strip_n) x on [a, b]; a cell with n uses the first n
    noise     standard-normal eps_bg (n_bg,) and eps_strip (max(strip_n),), shared by every cell of the toy
    queries   n_query points evenly spaced on [a + query_margin, b - query_margin]
Cell (n, s) of toy t, one of len(strip_n) x len(strip_sigma):
    sigma(x) = sigma_bg (1 - h(x)) + s h(x),  h = logistic((x - a)/w) - logistic((x - b)/w), w = edge_width
    context  = the background points + the first n strip points, y = f(x) + sigma(x) eps
So all cells of a toy share the function, the background x, the strip draw and the noise draws; only the strip's
point count and noise level change (the background y move only within a few edge widths of the strip, through h).
Truth per query (§4.1): A = sigma(x*)/sqrt(pi), E(q_m) = ∫(F_m - Φ_τ)^2 with Φ_τ = N(f(x*), sigma(x*)^2). With s = 0
the queries keep a small residual sigma_bg (1 - h) near the strip edges (at most ~8 % of sigma_bg at the outer
queries, ~1e-4 sigma_bg at the centre; h decays as exp(-d / edge_width) away from the strip), so the s = 0 row's true A is close to, not exactly, 0: hence a_floor.

Cell value (§3.3): per model and cell, log2(mean estimate / mean truth) over all toys and queries of the cell, the
mean first and the ratio second; for A in the s = 0 row, a_floor is added to both means. The value is kept
unclipped (it is the number printed in each cell); only the figures' colour scale saturates at ± clip_log2.

RNG streams (§11): [base_seed, T2_TAG, t, k] with k = 0 theta, 1 strip position, 2 background (n_bg, sigma_bg,
x_bg, in that order), 3 strip x, 4 eps_bg, 5 eps_strip; model fit [base_seed, T2_TAG, t, 6, i_n, i_s].
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
import toy as toy_mod

T2_TAG = 2


def _loguniform(rng, lo_hi):
    lo, hi = np.log(lo_hi[0]), np.log(lo_hi[1])
    return float(np.exp(rng.uniform(lo, hi)))


@dataclass
class ProbeToy:
    index: int
    theta: np.ndarray        # (J,) base-family weights
    a: float                 # strip [a, b]
    b: float
    d_bg: float              # background density, points per unit of x (n_bg / background length)
    sigma_bg: float
    x_bg: np.ndarray         # (n_bg,) background context x, outside [a, b]
    x_strip: np.ndarray      # (max strip_n,) nested strip draw
    eps_bg: np.ndarray
    eps_strip: np.ndarray
    x_qry: np.ndarray        # (n_query,)
    hcfg: dict
    tcfg: dict

    def f(self, x):
        return toy_mod.base_basis(np.asarray(x, float), self.tcfg) @ self.theta

    def h(self, x):
        return toy_mod.strip_indicator(x, self.a, self.b, self.hcfg["edge_width"])

    def sigma(self, x, sigma_strip):
        h = self.h(x)
        return self.sigma_bg * (1.0 - h) + sigma_strip * h

    def cell(self, i_n, i_s):
        return Cell(self, i_n, i_s)

    def cells(self):
        return [self.cell(i_n, i_s) for i_s in range(len(self.hcfg["strip_sigma"]))
                for i_n in range(len(self.hcfg["strip_n"]))]


@dataclass
class Cell:
    """One (toy, strip count, strip noise) task, with the adapter interface of toy.ToyTask: context(n), x_qry,
    tcfg (x_range), f_qry, sigma_qry."""
    toy: ProbeToy
    i_n: int
    i_s: int
    tcfg: dict = field(init=False)

    def __post_init__(self):
        self.tcfg = self.toy.tcfg

    @property
    def n_strip(self):
        return int(self.toy.hcfg["strip_n"][self.i_n])

    @property
    def sigma_strip(self):
        return float(self.toy.hcfg["strip_sigma"][self.i_s])

    @property
    def n_context(self):
        return len(self.toy.x_bg) + self.n_strip

    def sigma(self, x):
        return self.toy.sigma(x, self.sigma_strip)

    def context(self, n=None):
        """(x, y) of the cell: the background points, then the first n_strip strip points. n, if given (the
        adapters pass it), must equal n_context."""
        assert n is None or n == self.n_context, (n, self.n_context)
        t = self.toy
        x = np.concatenate([t.x_bg, t.x_strip[:self.n_strip]])
        eps = np.concatenate([t.eps_bg, t.eps_strip[:self.n_strip]])
        return x, t.f(x) + self.sigma(x) * eps

    @property
    def x_qry(self):
        return self.toy.x_qry

    @property
    def f_qry(self):
        return self.toy.f(self.toy.x_qry)

    @property
    def sigma_qry(self):
        return self.sigma(self.toy.x_qry)


def _rng(proto, t, k):
    return np.random.default_rng([proto["base_seed"], T2_TAG, t, k])


def make_toy(t, proto=None, hcfg=None, tcfg=None):
    proto = proto or config.protocol()
    hcfg = hcfg or config.heatmap()
    tcfg = tcfg or config.toy_function()
    lo, hi = tcfg["x_range"]
    w = hcfg["strip_width"]
    s_lo, s_hi = hcfg["strip_range"]
    assert lo <= s_lo and s_hi <= hi and s_hi - s_lo >= w

    theta = _rng(proto, t, 0).normal(0.0, toy_mod.theta_scale(tcfg), tcfg["J"])
    a = float(_rng(proto, t, 1).uniform(s_lo, s_hi - w))
    b = a + w
    rng = _rng(proto, t, 2)
    n_bg = int(rng.integers(hcfg["bg_n"][0], hcfg["bg_n"][1] + 1))
    sigma_bg = _loguniform(rng, hcfg["bg_sigma"])
    d_bg = n_bg / (hi - lo - w)
    x_bg = lo + rng.uniform(0.0, hi - lo - w, n_bg)
    x_bg = np.where(x_bg >= a, x_bg + w, x_bg)
    n_max = max(hcfg["strip_n"])
    x_strip = _rng(proto, t, 3).uniform(a, b, n_max)
    eps_bg = _rng(proto, t, 4).standard_normal(n_bg)
    eps_strip = _rng(proto, t, 5).standard_normal(n_max)
    m = hcfg["query_margin"]
    x_qry = np.linspace(a + m, b - m, hcfg["n_query"])
    return ProbeToy(int(t), theta, a, b, d_bg, sigma_bg, x_bg, x_strip, eps_bg, eps_strip, x_qry, hcfg, tcfg)


def fit_rng(proto, t, i_n, i_s):
    """Model-fit stream [base, T2_TAG, toy, 6, i_n, i_s] (§11)."""
    return np.random.default_rng([proto["base_seed"], T2_TAG, t, 6, i_n, i_s])


def cell_values(df, hcfg):
    """One row per cell (i_s, i_n) from the raw query rows of one model: the means of Â, A, Ê, E over its toys and
    queries and the signed values log2(mean estimate / mean truth), unclipped (§3.3)."""
    g = df.groupby(["i_s", "i_n"])
    out = g.agg(n_strip=("n_strip", "first"), sigma_strip=("sigma_strip", "first"), n_toys=("toy", "nunique"),
                n_queries=("A_true", "size"), A_hat=("A_hat", "mean"), A_true=("A_true", "mean"),
                E_hat=("E_hat", "mean"), E_true=("E_true", "mean"),
                sigma_clip_rate=("sigma_clip_rate", "mean"), fit_seconds=("fit_seconds", "mean")).reset_index()
    floor = np.where(out.sigma_strip == 0, hcfg["a_floor"], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["value_A"] = np.log2((out.A_hat + floor) / (out.A_true + floor))
        out["value_E"] = np.log2(out.E_hat / out.E_true)
    return out


def value_matrix(cells, hcfg, col):
    """(len(strip_sigma), len(strip_n)) matrix of one value column; NaN where a cell has no outputs."""
    M = np.full((len(hcfg["strip_sigma"]), len(hcfg["strip_n"])), np.nan)
    for r in cells.itertuples():
        M[int(r.i_s), int(r.i_n)] = getattr(r, col)
    return M


def toy_table(toys):
    """One row per toy: its background and strip."""
    return pd.DataFrame([{"toy": t.index, "strip_a": t.a, "strip_b": t.b, "d_bg": t.d_bg, "sigma_bg": t.sigma_bg,
                          "n_bg": len(t.x_bg), "n_context_max": len(t.x_bg) + len(t.x_strip)} for t in toys])
