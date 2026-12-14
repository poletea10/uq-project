"""TabUD: the WP2 heads on the frozen TabICLv2 regressor (evaluation_protocol.md §5.7; experiment1_uq_heads).

A_hat is the aleatoric head's Â and E_hat the epistemic head's Ê_dir, used directly (proposal §3.2): the heads
predict them, so there is no member family to project. Both come out of `tabud.inference.TabUDRegressor` already in
y units (the heads live in TabICLv2's z-normalized units; CRPS entropy and divergence are 1-homogeneous, so they are
multiplied by the context's y scale there). q_m is TabICLv2's own forecast on the raw training-mode route
(training_design.md Architecture §1, "Forward route", the route the heads were trained on), as a CDF
piecewise-linear through its 999 raw quantiles at levels k/1000, 0 below the first and 1 above the last: the same
convention as the TabICLv2 adapter (§5.6).
e_total is that CDF's exact entropy. extras: the quantiles, Â, Ê_dir, tabud's own e(q_theta) and the amortization
gap e(q_theta) - Â (proposal §3.5), the y scale and the checkpoints used.

WHICH CHECKPOINTS: the method config's `checkpoint`, a list of one or two strings (01_toy.py --checkpoint):
    bestA, bestB      the best checkpoints of that arm on WP2's validation bank so far, searched in every run under
                      tabud.paths.RUNS_ROOT (/private/groups/ioannidislab/UQ_decoupling_exp_new/runs) in the p = 0
                      cell, i.e. selected by UNWEIGHTED pooled val MSE
                      (tabud.inference.best_by_validation: A per head, so Â and Ê_dir may come from different head
                      pairs; B one configuration as a whole). bestA_p1 / bestB_p1 select in the p = 1 cell (weighted
                      val MSE). The prior and seed of the cell come from the config (`prior`, `seed`).
    PATH [PATH_E]     any checkpoint file(s) of arm A or B under tabud.paths.RUNS_ROOT (tabud.inference,
                      CHECKPOINTS): two A best files (<pair>_A.pt, <pair>_E.pt), one B best file, or a stage file
                      with `pair`. Files outside RUNS_ROOT are refused: only the WP2 runs are evaluation options.
Each choice writes to its own method id, tabud_<tag> (evaluate.tabud_method): tag = the keyword, or --tag for paths.

`signature(mcfg)` names the exact checkpoint files loaded (path and modification time): best files are overwritten
while a run trains, so evaluate refuses to reuse outputs whose signature differs from the current one.
"""
import os
import re
import time
from pathlib import Path

import numpy as np

from adapters.base import UQOutput
from adapters.tabiclv2 import quantile_levels
from forecasts import QuantileForecast

BEST_KEY = re.compile(r"^best(?P<arm>[AB])(?:_p(?P<p>[01]))?$")
_REGRESSORS = {}       # one model per configuration and process (the backbone takes seconds to load)


def to_output(qs, A, E, e_q=None, fit_seconds=np.nan, extras=None):
    """Conversion only: raw quantiles (q, K) and the heads' Â, Ê_dir (q,), y units -> UQOutput."""
    qs = np.asarray(qs, float)
    A, E = np.asarray(A, float), np.asarray(E, float)
    assert A.shape == E.shape == (qs.shape[0],), "one Â and one Ê_dir per query"
    fc = QuantileForecast(qs, quantile_levels(qs.shape[1]))
    ex = dict(extras or {})
    ex.update(quantiles=qs.astype(np.float32), A_head=A, E_head=E)
    if e_q is not None:
        e_q = np.asarray(e_q, float)
        ex.update(e_q=e_q, amortization_gap=e_q - A)
    return UQOutput(A, E, fc.entropy(), fc, fit_seconds, ex, n_forward=1)


def check_spec(checkpoint):
    """Validate a `checkpoint` spec: one best keyword, or one or two file paths under tabud.paths.RUNS_ROOT."""
    from tabud.paths import RUNS_ROOT
    spec = [str(c) for c in checkpoint]
    assert 1 <= len(spec) <= 2, f"checkpoint: one keyword (bestA, bestB, ...) or one or two paths, got {spec}"
    if any(BEST_KEY.match(c) for c in spec):
        assert len(spec) == 1, f"a best keyword stands alone, got {spec}"
    else:
        for c in spec:
            assert os.path.isfile(c), f"checkpoint file not found: {c}"
            assert Path(c).resolve().is_relative_to(RUNS_ROOT.resolve()), (
                f"{c} is not under {RUNS_ROOT}: only the WP2 runs' checkpoints are evaluation options")
    return spec


def _mtimes(paths):
    return tuple(os.stat(p).st_mtime_ns for p in paths)


def _load(mcfg):
    import torch
    from tabud.inference import TabUDRegressor, best_by_validation
    from tabud.model._backbone import DEFAULT_BACKBONE

    kw = dict(backbone_path=mcfg.get("backbone") or DEFAULT_BACKBONE,
              device=mcfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    spec = check_spec(mcfg["checkpoint"])
    m = BEST_KEY.match(spec[0])
    for _ in range(3):        # a best file replaced while it was being loaded: load again
        selection = None
        if m:
            selection = best_by_validation(m["arm"], p=int(m["p"] or 0), prior=mcfg.get("prior", "carved"),
                                           seed=int(mcfg.get("seed", 0)))
            paths = [str(selection.path_A), str(selection.path_E)]
        else:
            paths = spec
        before = _mtimes(paths)
        reg = TabUDRegressor(paths[0], paths[1] if len(paths) > 1 else None, pair=mcfg.get("pair"), **kw)
        if _mtimes(paths) == before:
            break
    else:
        raise RuntimeError(f"checkpoint files keep changing while being loaded: {paths}")
    reg.selection = selection
    reg.signature = ";".join(f"{p}@{t}" for p, t in dict(zip(paths, before)).items())
    print(f"TabUD: {reg!r}", flush=True)
    if selection is not None:
        print(f"TabUD {spec[0]} (p = {selection.p}, prior {selection.prior}, seed {selection.seed}): "
              f"{selection.describe()}", flush=True)
    return reg


def regressor(mcfg):
    key = tuple(sorted((k, str(v)) for k, v in mcfg.items()))
    if key not in _REGRESSORS:
        _REGRESSORS[key] = _load(mcfg)
    return _REGRESSORS[key]


def signature(mcfg):
    return regressor(mcfg).signature


def run(task, n, rng, proto, mcfg):
    x, y = task.context(n)
    reg = regressor(mcfg)
    t0 = time.perf_counter()
    reg.fit(x.reshape(-1, 1), y)
    u = reg.predict_uncertainty(task.x_qry.reshape(-1, 1))
    fit_seconds = time.perf_counter() - t0
    extras = {"y_scale": reg.y_std, "arm_A": reg.arm["A"], "arm_E": reg.arm["E"],
              "checkpoint_A": reg.specs["A"].path, "checkpoint_E": reg.specs["E"].path,
              "model_signature": reg.signature,
              "selection": "" if reg.selection is None else reg.selection.describe()}
    return to_output(u["quantiles"], u["A"], u["E"], u["e_q"], fit_seconds, extras)
