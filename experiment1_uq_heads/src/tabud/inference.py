"""Inference with a trained TabUD model: TabICLv2's forecast plus the aleatoric (Â) and epistemic (Ê_dir) heads,
for any query set, from either arm (A, B) and any checkpoint (training_design.md Architecture §1, §4).

    from tabud.inference import TabUDRegressor

    reg = TabUDRegressor.from_best("A")                  # the selected checkpoints of an arm (BEST, filled after the
                                                          # selection, training_protocol.md §9.2)
    reg = TabUDRegressor.from_validation("A", p=0)       # the best checkpoints on the validation bank SO FAR, searched
                                                          # in every run under RUNS_ROOT (best_by_validation)
    reg = TabUDRegressor("runs/A_carved_seed0/stage3/best/A_lr1e-3_p1_A.pt",
                          "runs/A_carved_seed0/stage3/best/A_lr1e-3_p1_E.pt")
    reg = TabUDRegressor("runs/A_carved_seed0/stage3/final.pt", pair="A_lr1e-3_p0")   # both heads of one pair
    reg = TabUDRegressor("runs/B_h3e-4_f3e-5_p1_carved_seed0/stage3/best/B_E.pt")     # B: fork + both heads
    reg.fit(X_train, y_train)                             # the context (raw units); nothing is trained
    reg.predict(X_test)                                   # the forecast's mean (like TabICLRegressor.predict)
    out = reg.predict_uncertainty(X_test)                 # {"quantiles", "median", "mean", "A", "E", "e_q"}

CHECKPOINTS (what `checkpoint_A` / `checkpoint_E` may point to)
    A best files         stage<s>/best/<pair>_A.pt and _E.pt: one head each, so both paths are needed (the best Â
                         and the best Ê_dir may come from different configurations, design Training §3)
    B best files         stage<s>/best/B_A.pt or B_E.pt: the whole model (fork + both heads); one path serves both
                         heads. Two different B files give each head its own fork.
    stage files          stage<s>/final.pt or latest.pt: every pair of the job; A jobs need `pair=` (e.g. A_lr1e-3_p1)
    A head's architecture (A = trunk on h_star, B = fork + trunk) is read from the checkpoint, and the backbone's
    sha256 must equal the one the checkpoint was trained on.

THE FORWARD ROUTE (design Architecture §1; protocol §1.3 "Forward route"): one raw TRAINING-MODE forward of the frozen
TabICLv2 regressor under no_grad, never eval mode and never TabICLRegressor. "Training mode" is only PyTorch's module
flag: nothing is trained, and dropout is 0. In eval mode tabicl switches to `_inference_forward`, a different path
(automatic batching, offloading, and mixed precision, use_amp=True by default); TabICLRegressor adds its own
preprocessing and an ensemble. Both give a different q_theta, while the heads' targets, the validation bank and every
validation number come from this exact fp32 forecast (Ê_dir is trained to ITS divergence). B's fork (tabicl blocks)
also runs in training mode, as it did in training and validation; the A heads have no mode-dependent layer. The rows are scaled as the training prior scaled them (`tabud.prior._postprocess`), with the
constants fitted on the CONTEXT only (the residual caveat of design Training §1: at deployment only context labels
exist): per column, a robust clamp at mean +- 4 std then standardization for X, and the same for y.

UNITS: everything returned is in the raw units of y. The forecast's quantiles are mapped back affinely
(q * s_y + m_y); Â, Ê_dir and e(q) are CRPS-entropy / divergence values, positively 1-homogeneous, so they are
multiplied by s_y (design Architecture §1, "Units"), where (m_y, s_y) are the standardization constants of the
clamped context labels.

Queries never attend to each other (only to the context), so long query sets are processed in chunks of
`query_chunk` rows with the same result per query.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from tabud.model._backbone import DEFAULT_BACKBONE, FrozenBackbone
from tabud.model._entropy import e_crps
from tabud.model._heads import HEADS, Fork, Head
from tabud.paths import RUNS_ROOT
from tabud.prior._postprocess import RobustClamp, Standardizer, YTransform

# The selected checkpoints, (Â file, Ê_dir file) per arm, under tabud.paths.RUNS_ROOT: filled after the selection of
# training_protocol.md §9.2 (step 1: learning rates per cell from validation; step 2: the final model from T3).
BEST: Dict[str, Tuple[Path, Path]] = {}
ARMS = ("A", "B")


_A_RUN = re.compile(r"^A_(?P<prior>carved|iid)_seed(?P<seed>\d+)$")
_A_PAIR = re.compile(r"^A_lr(?P<lr>[^_]+)_p(?P<p>\d+)$")
_B_RUN = re.compile(r"^B_h(?P<h>[^_]+)_f(?P<f>[^_]+)_p(?P<p>\d+)_(?P<prior>carved|iid)_seed(?P<seed>\d+)$")


@dataclass
class Selection:
    """The result of `best_by_validation`: one checkpoint file per head, and where each choice came from
    ({"A": {...}, "E": {...}}: run, pair, stage, global_step, val_mse, path)."""
    arm: str
    p: int
    prior: str
    seed: int
    path_A: Path
    path_E: Path
    info: Dict[str, dict] = field(default_factory=dict)

    def describe(self) -> str:
        return "; ".join(f"{h}: {d['run']}/{d['pair']} (stage {d['stage']}, global step {d['global_step']}, "
                         f"val MSE {d['val_mse']:.6g})" for h, d in self.info.items())


def _best_entries(arm: str, p: int, prior: str, seed: int, runs_root: Path) -> List[dict]:
    """Every (run, pair, head) best entry of the (arm, p, prior, seed) cell, from each run's best_index.json."""
    rows = []
    for idx in sorted(Path(runs_root).glob(f"{arm}_*/best_index.json")):
        run = idx.parent.name
        m = (_A_RUN if arm == "A" else _B_RUN).match(run)
        if m is None or m["prior"] != prior or int(m["seed"]) != seed or (arm == "B" and int(m["p"]) != p):
            continue
        for pair, heads in json.loads(idx.read_text()).items():
            if arm == "A":
                pm = _A_PAIR.match(pair)
                if pm is None or int(pm["p"]) != p:
                    continue
            for h, d in heads.items():
                rows.append(dict(d, run=run, pair=pair, head=h, path=Path(d["path"])))
    return rows


def best_by_validation(arm: str, p: int = 0, prior: str = "carved", seed: int = 0,
                       runs_root: Path = RUNS_ROOT) -> Selection:
    """The best checkpoints of one (arm, p, prior) cell on the validation bank so far, by the rule of
    training_protocol.md §9.2 step 1, read from the best_index.json of every run under runs_root
    (tabud.paths.RUNS_ROOT; finished or still running).

    The val MSE is the pooled full-bank MSE under the cell's own weighting, as each run's BestTracker recorded it:
    UNWEIGHTED for p = 0 (val/mse_<h>/all), weighted for p = 1 (val/wmse_<h>/all). The selection is made on the
    seed-`seed` sweep only (seed 0; seeds 1-2 exist only for the winners, for error bars).
      A  per head: the pair (head LR) with the lowest val MSE for that head, so Â and Ê_dir may come from different
         pairs (two A best files, <pair>_A.pt and <pair>_E.pt).
      B  the configuration as a whole, since its heads share the fork: the run with the lowest
         MSE_A / ref_A + MSE_E / ref_E, where ref_h is the best A val MSE of head h in the same (p, prior, seed)
         cell (the raw sum if no A run exists yet); its B_A.pt and B_E.pt files.
    A run's best files are overwritten while it trains: the selection is the state at call time."""
    assert arm in ("A", "B"), arm
    rows = _best_entries(arm, p, prior, seed, runs_root)
    if not rows:
        raise FileNotFoundError(f"no arm-{arm} run with p = {p}, prior {prior!r}, seed {seed} has a best_index.json "
                                f"under {runs_root}")
    best: Dict[str, dict] = {}
    if arm == "A":
        for h in HEADS:
            cand = [r for r in rows if r["head"] == h]
            assert cand, f"no best {h} head in the arm-A runs of the cell"
            best[h] = min(cand, key=lambda r: r["val_mse"])
    else:
        try:
            ref = {h: d["val_mse"] for h, d in best_by_validation("A", p, prior, seed, runs_root).info.items()}
        except FileNotFoundError:
            ref = {h: 1.0 for h in HEADS}
        by_run: Dict[str, Dict[str, dict]] = {}
        for r in rows:
            by_run.setdefault(r["run"], {})[r["head"]] = r
        complete = {run: d for run, d in by_run.items() if set(d) == set(HEADS)}
        assert complete, "no arm-B run of the cell has both best heads yet"
        run = min(complete, key=lambda k: sum(complete[k][h]["val_mse"] / ref[h] for h in HEADS))
        best = complete[run]
    for h, r in best.items():
        assert r["path"].exists(), f"{r['path']} is listed in {r['run']}/best_index.json but does not exist"
    info = {h: {k: best[h][k] for k in ("run", "pair", "stage", "global_step", "val_mse")} | {"path": str(best[h]["path"])}
            for h in HEADS}
    return Selection(arm, p, prior, seed, best["A"]["path"], best["E"]["path"], info)


def _arm(name: str, path) -> str:
    if name not in ARMS:
        raise ValueError(f"{path}: unknown arm {name!r} (expected one of {ARMS})")
    return name


def _load(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _sub_state(state: dict, prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


class _HeadSpec:
    """One head (h = "A" or "E") read from a checkpoint: its arm, its weights and, for B, its fork's weights."""

    def __init__(self, path, h: str, pair: Optional[str]):
        self.path, self.h = str(path), h
        ck = _load(path)
        self.sha = ck.get("backbone_sha256")
        self.fork_state, self.k = None, None
        if "head" in ck:                                           # A best file: one head
            assert ck["which"] == h, (f"{path} holds the {ck['which']} head, not {h}: pass the "
                                      f"{'_A' if h == 'A' else '_E'}.pt file")
            self.arm, self.state = _arm(ck["arm"], path), ck["head"]
        elif "pair" in ck and "fork" in ck:                        # B best file: fork + both heads
            self.arm, self.state, self.fork_state = "B", _sub_state(ck["pair"], f"{h}."), ck["fork"]
            self.k = int(ck["k"])
        elif "heads" in ck:                                        # stage file: latest.pt / final.pt
            if ck["arm"] == "B":
                self.arm, self.k = "B", int(ck["config"]["k"])
                self.state, self.fork_state = _sub_state(ck["heads"]["pair"], f"{h}."), ck["heads"]["fork"]
            else:
                assert pair is not None and pair in ck["heads"], (
                    f"{path} holds pairs {sorted(ck['heads'])}: choose one with pair=")
                self.arm, self.state = _arm(pair.split("_")[0], path), _sub_state(ck["heads"][pair], f"{h}.")
        else:
            raise ValueError(f"{path} is not a TabUD checkpoint")

    def build(self, backbone: FrozenBackbone, device) -> Tuple[Head, Optional[Fork]]:
        head = Head()
        head.load_state_dict(self.state)
        fork = None
        if self.arm == "B":
            fork = Fork(backbone, k=self.k)
            fork.load_state_dict(self.fork_state)
            fork = fork.to(device).train()     # training mode, as in training and validation (module
                                               # docstring, THE FORWARD ROUTE)
        return head.to(device).eval(), fork


class TabUDRegressor:
    """sklearn-style TabUD regressor (module docstring). `fit` stores and scales the context; nothing is trained.

    checkpoint_A   checkpoint of the aleatoric head (module docstring, CHECKPOINTS)
    checkpoint_E   checkpoint of the epistemic head (default: checkpoint_A, for files that hold both heads)
    pair           for an A job's stage file: which pair (e.g. "A_lr1e-3_p1")
    backbone_path  the frozen TabICLv2 regressor (default: the one the heads were trained on)
    device         "cuda" if available, else "cpu"
    query_chunk    queries per forward
    """

    def __init__(self, checkpoint_A, checkpoint_E=None, pair: Optional[str] = None,
                 backbone_path=DEFAULT_BACKBONE, device: Optional[str] = None, query_chunk: int = 4096):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.specs = {"A": _HeadSpec(checkpoint_A, "A", pair), "E": _HeadSpec(checkpoint_E or checkpoint_A, "E", pair)}
        ks = {s.k for s in self.specs.values() if s.arm == "B"}
        assert len(ks) <= 1, "the two B heads come from forks of different depths"
        self.backbone = FrozenBackbone(backbone_path, self.device, fork_k=ks.pop() if ks else None)
        for h, s in self.specs.items():
            assert s.sha is None or s.sha == self.backbone.sha256, (
                f"the {h} head ({s.path}) was trained on another backbone (sha256 {str(s.sha)[:12]}...)")
        self.heads: Dict[str, nn.Module] = {}
        self.forks: Dict[str, Optional[Fork]] = {}
        for h, s in self.specs.items():
            self.heads[h], self.forks[h] = s.build(self.backbone, self.device)
        self.query_chunk = int(query_chunk)
        self.arm = {h: s.arm for h, s in self.specs.items()}
        self.selection: Optional[Selection] = None       # set by from_validation

    @classmethod
    def from_best(cls, arm: str, **kw) -> "TabUDRegressor":
        """The selected checkpoints of an arm, "A" or "B" (BEST)."""
        if arm not in BEST:
            raise KeyError(f"no selected checkpoint for arm {arm!r} yet (BEST is filled after the selection, "
                           "training_protocol.md §9.2)")
        path_A, path_E = BEST[arm]
        return cls(path_A, path_E, **kw)

    @classmethod
    def from_validation(cls, arm: str, p: int = 0, prior: str = "carved", seed: int = 0, runs_root=RUNS_ROOT,
                        **kw) -> "TabUDRegressor":
        """The best checkpoints of an (arm, p, prior) cell on the validation bank so far (`best_by_validation`);
        the choice is kept in `.selection`."""
        sel = best_by_validation(arm, p, prior, seed, runs_root)
        reg = cls(sel.path_A, sel.path_E, **kw)
        reg.selection = sel
        return reg

    # ----- sklearn-style API

    def fit(self, X, y) -> "TabUDRegressor":
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        y = torch.as_tensor(np.asarray(y, dtype=np.float32)).reshape(-1)
        assert X.ndim == 2 and X.shape[0] == y.shape[0] and X.shape[0] >= 2, "X (n, d) and y (n,), n >= 2"
        assert bool(torch.isfinite(X).all() and torch.isfinite(y).all()), "missing values are not supported"
        self.x_clamp = RobustClamp.fit(X)
        self.x_scale = Standardizer.fit(self.x_clamp.apply(X))
        self.y_tf = YTransform.fit(y)
        self.y_mean = float(self.y_tf.scale.mean.reshape(-1)[0])
        self.y_std = float(self.y_tf.scale.std.reshape(-1)[0])
        self.X_ctx = self._scale_X(X)
        self.y_ctx = self.y_tf.apply(y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X, output_type: str = "mean"):
        """output_type: "mean" or "median" of the forecast (n,), "quantiles" (n, 999), or "uncertainty" (dict)."""
        out = self.predict_uncertainty(X)
        if output_type == "uncertainty":
            return out
        assert output_type in ("mean", "median", "quantiles"), output_type
        return out[output_type]

    def predict_quantiles(self, X) -> np.ndarray:
        return self.predict_uncertainty(X)["quantiles"]

    @torch.no_grad()
    def predict_uncertainty(self, X) -> Dict[str, np.ndarray]:
        """Raw y units. quantiles (n, 999) at levels k/1000 (raw, possibly unsorted, as TabICLv2 returns them);
        median (n,), mean (n,) = the quantiles' average; A = Â (n,); E = Ê_dir (n,); e_q = e_CRPS(q_theta) (n,)."""
        assert hasattr(self, "X_ctx"), "call fit(X_train, y_train) first"
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        assert X.ndim == 2 and X.shape[1] == self.n_features_in_, f"X must be (n, {self.n_features_in_})"
        Xq = self._scale_X(X)
        parts = {k: [] for k in ("q", "A", "E", "e_q")}
        for lo in range(0, len(Xq), self.query_chunk):
            rows = torch.cat([self.X_ctx, Xq[lo:lo + self.query_chunk]])[None]
            out = self.backbone(rows, self.y_ctx[None])
            fork_h = {}
            for h in HEADS:
                if self.arm[h] == "A":
                    inp = out.h_star
                else:
                    key = id(self.forks[h])
                    if key not in fork_h:
                        fork_h[key] = self.forks[h](out.fork_input, out.train_size)
                    inp = fork_h[key]
                parts[h].append(self.heads[h](inp)[0].double().cpu())
            parts["q"].append(out.q[0].double().cpu())
            parts["e_q"].append(e_crps(out.q[0].double()).cpu())
        q = torch.cat(parts["q"]).numpy() * self.y_std + self.y_mean
        qs = np.sort(q, axis=1)
        return dict(quantiles=q, median=qs[:, qs.shape[1] // 2], mean=q.mean(axis=1),
                    A=torch.cat(parts["A"]).numpy() * self.y_std, E=torch.cat(parts["E"]).numpy() * self.y_std,
                    e_q=torch.cat(parts["e_q"]).numpy() * self.y_std)

    # ----- helpers

    def _scale_X(self, X: torch.Tensor) -> torch.Tensor:
        return self.x_scale.apply(self.x_clamp.apply(X)).to(self.device)

    def __repr__(self) -> str:
        return (f"TabUDRegressor(A: {self.arm['A']} {self.specs['A'].path}, E: {self.arm['E']} "
                f"{self.specs['E'].path}, device {self.device})")
