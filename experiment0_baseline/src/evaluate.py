"""Method registry and the per-task evaluation of T1 (toy set) and T2 (error heatmap) (evaluation_protocol.md §2,
§3, §11).

run_toy fits one method on one (toy rung, n), computes the realized truth A and E(q_m) of its own
forecast, and writes one parquet (one row per query) to outputs/raw/toy/{method}/, plus the adapter's
native extras next to it. Each row also carries the 5/50/95 % quantiles of q_m (by CDF inversion), so the
figures never need to rebuild the forecast. run_heatmap_cell does the same for one probe-strip cell
(heatmap.Cell) into outputs/raw/heatmap/{method}/. Existing outputs are reused unless overwrite.

METHOD IDS. A method id names one output folder. It is the method itself ("hgp", "tabiclv2") or, for TabUD,
"tabud_<tag>", one per checkpoint choice (tabud_method; adapters/tabud.py): tabud_bestA, tabud_bestB, tabud_bestA_p1,
tabud_bestB_p1, or the --tag given with explicit checkpoint paths. The adapter is the id's family ("tabud" for every
tabud_<tag>). The T1/T2 models are the heteroscedastic GP, Dec-ICL, KumoL-Epi and TabUD (§5.2); TabICLv2 is
total-only (backbone check).
"""
import importlib
import os
import re

import numpy as np
import pandas as pd

import config
import toy
import truth

FAMILIES = ("hgp", "tabiclv2", "decicl", "kumol_epi", "tabud")
# Runnable T1/T2 models. Dec-ICL and KumoL-Epi join when their adapters (adapters/decicl.py, adapters/kumol_epi.py;
# §5.4, §5.5) exist.
TOY_FAMILIES = ("hgp", "tabud")
FIGURE_FAMILIES = ("hgp", "decicl", "kumol_epi", "tabud")   # T1/T2 models drawn when they have outputs
TOTAL_ONLY = ("tabiclv2",)        # backbone check only
QUANTILE_LEVELS = (0.05, 0.5, 0.95)
_TAG = re.compile(r"^[A-Za-z0-9.+-][A-Za-z0-9_.+-]*$")


def family(method):
    fam = "tabud" if method.startswith("tabud_") else method
    assert fam in FAMILIES and method != "tabud", (f"unknown method {method}; choose from "
                                                   f"{', '.join(f for f in FAMILIES if f != 'tabud')}, tabud_<tag>")
    return fam


def adapter(method):
    return importlib.import_module(f"adapters.{family(method)}")


def tabud_method(checkpoint, pair=None, tag=None):
    """(method id, method config) of one TabUD checkpoint choice (adapters/tabud.py, WHICH CHECKPOINTS).
    checkpoint: [keyword] (bestA, bestB, bestA_p1, bestB_p1) or [PATH] / [PATH_A, PATH_E]; tag names the
    outputs and is required for paths (a keyword is its own tag unless one is given)."""
    from adapters import tabud
    spec = tabud.check_spec(checkpoint)
    if tabud.BEST_KEY.match(spec[0]):
        assert pair is None, "pair is for stage files, not best keywords"
        tag = tag or spec[0]
    assert tag, "explicit checkpoint paths need --tag, which names their outputs (outputs/raw/toy/tabud_<tag>/)"
    assert _TAG.match(tag), f"tag {tag!r}: letters, digits and _ . + - only"
    mcfg = dict(config.methods()["tabud"], checkpoint=spec)
    if pair is not None:
        mcfg["pair"] = pair
    return f"tabud_{tag}", mcfg


def fit_rng(proto, tcfg, rung_k, n):
    """Model-fit stream [base, toy_seed, rung, 3, n] (§11)."""
    return np.random.default_rng([proto["base_seed"], tcfg["toy_seed"], rung_k, 3, n])


def _col(v, m):
    return np.full(m, np.nan) if v is None else np.asarray(v, float)


def _atomic_write(df, extras, raw_file, extras_file):
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_x = extras_file.with_name(extras_file.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp_x, **{k: np.asarray(v) for k, v in extras.items()})
    os.replace(tmp_x, extras_file)
    tmp = raw_file.with_suffix(f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, raw_file)


def _adapter_and_config(method, mcfg):
    """(adapter module, method config, checkpoint signature) of a method id."""
    ad = adapter(method)
    if mcfg is None:
        assert family(method) != "tabud", "TabUD ids need their config from evaluate.tabud_method"
        mcfg = config.methods()[method]
    return ad, mcfg, (ad.signature(mcfg) if hasattr(ad, "signature") else "")


def _reuse(raw_file, signature, method):
    """The saved outputs, if they exist and were made with the checkpoints the method loads now; None if absent.
    Raises on a signature mismatch (rerun with overwrite)."""
    if not raw_file.exists():
        return None
    df = pd.read_parquet(raw_file)
    saved = df["model_signature"].iloc[0] if "model_signature" in df else ""
    if saved != signature:
        raise RuntimeError(f"{raw_file} was made with other checkpoints than {method} loads now "
                           f"(saved: {saved or 'none'}; now: {signature}): rerun with --overwrite")
    return df


def run_toy(method, rung_k, n, overwrite=False, verbose=True, mcfg=None):
    """mcfg: the method's config (default: its configs/methods.yaml entry; TabUD ids need tabud_method's).
    Saved outputs are reused only if they were made with the checkpoints the adapter loads now (its
    `signature`, for adapters that have one); otherwise this raises and asks for overwrite."""
    ad, mcfg, signature = _adapter_and_config(method, mcfg)
    raw_file = config.toy_raw_path(method, rung_k, n)
    if not overwrite and (df := _reuse(raw_file, signature, method)) is not None:
        return df
    proto, tcfg = config.protocol(), config.toy_function()
    task = toy.load_task(rung_k, proto, tcfg)
    out = ad.run(task, n, fit_rng(proto, tcfg, rung_k, n), proto, mcfg)

    m = len(task.x_qry)
    A_true = truth.aleatoric(task.sigma_qry)
    E_true = truth.epistemic(out.cdf, task.f_qry, task.sigma_qry, proto)
    qs = out.cdf.quantiles(QUANTILE_LEVELS, proto)
    df = pd.DataFrame({
        "method": method, "rung": rung_k, "n": n, "toy_seed": tcfg["toy_seed"],
        "q_idx": np.arange(m), "x": task.x_qry, "f_true": task.f_qry, "sigma_true": task.sigma_qry,
        "A_true": A_true, "E_true": E_true,
        "A_hat": _col(out.A_hat, m), "E_hat": _col(out.E_hat, m), "e_total": _col(out.e_total, m),
        "q05": qs[:, 0], "q50": qs[:, 1], "q95": qs[:, 2],
        **task.query_regions(),
        "fit_seconds": out.fit_seconds, "n_forward": out.n_forward, "sigma_clip_rate": out.sigma_clip_rate,
        "model_signature": signature})
    if verbose:
        a = "" if out.A_hat is None else f" A_hat~{np.median(out.A_hat):.3g} (A~{np.median(A_true):.3g})"
        e = "" if out.E_hat is None else f" E_hat~{np.median(out.E_hat):.3g}"
        print(f"[{method} toy rung{rung_k} n={n}]{a}{e} e_total~{np.median(out.e_total):.3g} "
              f"E_true~{np.median(E_true):.3g} clip {out.sigma_clip_rate:.2g} fit {out.fit_seconds:.1f}s",
              flush=True)
    _atomic_write(df, out.extras, raw_file, config.toy_extras_path(method, rung_k, n))
    return df


def run_heatmap_cell(method, cell, overwrite=False, verbose=True, mcfg=None):
    """T2: fit one method on one probe-strip cell (heatmap.Cell) and write one parquet (one row per query) to
    outputs/raw/heatmap/<method id>/, plus the adapter's extras next to it. Reuse as in run_toy."""
    import heatmap as hm
    ad, mcfg, signature = _adapter_and_config(method, mcfg)
    t = cell.toy
    raw_file = config.heatmap_raw_path(method, t.index, cell.n_strip, cell.sigma_strip)
    if not overwrite and (df := _reuse(raw_file, signature, method)) is not None:
        return df
    proto = config.protocol()
    out = ad.run(cell, cell.n_context, hm.fit_rng(proto, t.index, cell.i_n, cell.i_s), proto, mcfg)

    m = len(cell.x_qry)
    f_q, s_q = cell.f_qry, cell.sigma_qry
    A_true = truth.aleatoric(s_q)
    E_true = truth.epistemic(out.cdf, f_q, s_q, proto)
    df = pd.DataFrame({
        "method": method, "toy": t.index, "i_n": cell.i_n, "i_s": cell.i_s, "n_strip": cell.n_strip,
        "sigma_strip": cell.sigma_strip, "q_idx": np.arange(m), "x": cell.x_qry, "f_true": f_q, "sigma_true": s_q,
        "A_true": A_true, "E_true": E_true,
        "A_hat": _col(out.A_hat, m), "E_hat": _col(out.E_hat, m), "e_total": _col(out.e_total, m),
        "n_context": cell.n_context, "d_bg": t.d_bg, "sigma_bg": t.sigma_bg, "strip_a": t.a, "strip_b": t.b,
        "fit_seconds": out.fit_seconds, "n_forward": out.n_forward, "sigma_clip_rate": out.sigma_clip_rate,
        "model_signature": signature})
    if verbose:
        a = "" if out.A_hat is None else f" A_hat {np.mean(out.A_hat):.3g} (A {np.mean(A_true):.3g})"
        e = "" if out.E_hat is None else f" E_hat {np.mean(out.E_hat):.3g} (E {np.mean(E_true):.3g})"
        print(f"[{method} heatmap toy{t.index:02d} n_strip={cell.n_strip} sigma_strip={cell.sigma_strip:g} "
              f"n_ctx={cell.n_context}]{a}{e} clip {out.sigma_clip_rate:.2g} fit {out.fit_seconds:.1f}s", flush=True)
    _atomic_write(df, out.extras, raw_file,
                  config.heatmap_extras_path(method, t.index, cell.n_strip, cell.sigma_strip))
    return df


def _method_ids(test, pattern):
    """Every T1/T2 method id with saved outputs of one test (folders of outputs/raw/<test>/; total-only excluded)."""
    root = config.RAW_DIR / test
    if not root.is_dir():
        return []
    ids = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            fam = family(d.name)
        except AssertionError:
            continue
        if fam in FIGURE_FAMILIES and any(d.glob(pattern)):
            ids.append(d.name)
    return ids


def toy_method_ids():
    return _method_ids("toy", "rung*_n*.parquet")


def heatmap_method_ids():
    return _method_ids("heatmap", "toy*_n*_sigma*.parquet")


def load_heatmap(method):
    """All saved T2 outputs of a method id (empty DataFrame if none)."""
    files = sorted((config.RAW_DIR / "heatmap" / method).glob("toy*_n*_sigma*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_toy(method, rungs=config.TOY_RUNGS):
    """All saved toy outputs of a method id (empty DataFrame if none)."""
    files = [f for k in rungs for f in sorted((config.RAW_DIR / "toy" / method).glob(f"rung{k}_n*.parquet"))]
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
