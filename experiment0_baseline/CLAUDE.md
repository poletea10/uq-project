# experiment0_baseline — WP3 of TabUD (evaluation and ablation study)

**Read `evaluation_protocol.md` (same folder) before writing any code.** It is the spec. This file only holds what must stay in view on every edit: the goal, the invariants, where things live, and the current status. If this file and the protocol disagree, the protocol wins. The research proposal (`../TabUD_research_proposal.md` §4) outranks both. Flag a disagreement rather than resolving it silently.

## Goal, in one line

Show where aleatoric/epistemic decompositions put their uncertainty against closed-form truth (T1 toy set, T2 error heatmap). Then check on real data whether the epistemic estimates rank the reducible error (T3) and whether TabUD's split ranks the forecast's loss (T4), selects useful data (T5, active learning) and guides context retrieval (T6).

## The six tests (protocol §2–§3, §7–§10)

| # | Test | Ground truth | Models | Output |
|---|---|---|---|---|
| T1 | Toy set: one curated 1-D function, toy rungs 0–3 (rung 3 = EpICL-style, f_base only), `n_grid` {64, 256, 1024, 4096} | Closed form | Heteroscedastic GP, Dec-ICL, KumoL-Epi, TabUD | 3×4 context figures per (model, toy rung 1–3): 12 appendix figures; two 2×4 paper figures (rungs 2 and 3, n = 1024) |
| T2 | Error heatmap over local data density × local noise (probe strip), 20 toys for every model | Closed form | Heteroscedastic GP, Dec-ICL, KumoL-Epi, TabUD | Per-model Â/Ê heatmaps (appendix), four Ê panels (`paper_E`) |
| T3 | Epistemic-ranking PRR: does Ê rank the realized CRPS gain from more data (256-row vs full context)? Also chooses TabUD's final model | Realized CRPS gain | Dec-ICL, KumoL-Epi, TabUD | Table + curves |
| T4 | Forecast-error-ranking PRR: does Â + Ê rank the forecast's realized CRPS better than e(q)? | Realized CRPS | TabUD | Table + curves |
| T5 | Active learning (two budgets of Braun et al.; rules random, k-center, e(q), Ê, Â) | Test-set performance | TabUD | Curves + tables |
| T6 | Context retrieval: Ê-greedy vs k-NN, random, e(q)-greedy | Realized CRPS and RMSE | TabUD | Tables |

- **Scope:** regression only.
- **Baselines:** heteroscedastic GP (T1, T2), Dec-ICL (Bergna et al., 2026) and KumoL-Epi (Braun et al., 2026). TabICLv2 is a total-only reference for the backbone check, not a baseline.
- **Shared data:** T3–T6 share the BeyondArena datasets and stored splits of protocol §6.
- **TabUD runs:** the four TabUD candidates (arms A and B, p = 0 and p = 1, LRs from WP2's validation) run on T3 to choose the final model. The final model runs on every test, and its ablation counterparts (other p, other arm, i.i.d. prior) on T2–T5.

## Invariants (break none of these)

- $\hat A$ is the average of **member** entropies; never convert a pre-aggregated variance split. A negative $\hat E$ from `project` means this rule was broken.
- The epistemic truth is **each model's own** excess risk $E(q_m)$, so every adapter must return its forecast `cdf`. TabUD's `e_total` is the forecast's own entropy, never Â + Ê.
- **Mean first, ratio second** (protocol §12, gotcha 6). A single realized excess or loss carries the scatter of protocol §4.5, so never grade Ê against one realized value, and never report R² or rank correlation against realized truth as a grade.
- On T3–T6, **test points never enter the context** (protocol §6).
- Validate the truth code (`00b`) and the adapter conversions (`00c`) before trusting any model output.
- Freeze the toy function (curated on $f$ only, never on model outputs), the row set and the T2 grid before the first run. The two recorded deviations are `n_grid` and toy rung 3 (protocol §1).
- Only WP2 checkpoints are evaluated. The TabUD adapter refuses files outside `tabud.paths.RUNS_ROOT`, so the first training round's checkpoints are never an option.

## Where things live (T1, backbone check and T2, implemented)

**T1 toy set**
- `src/toy.py`: curated $f$, $\sigma_k(x)$ (`none`, `constant`, `bump`, `ramp`), the two context samplers (sparse strip for rungs 0–2; support minus hole for rung 3, own stream `[base, toy_seed, 4]`), `ToyTask` (`f` is f_base on rung 3; `query_regions`, `shaded_regions`).
- `src/config.py`: `TOY_RUNGS` (0–3), `GATED_RUNGS` (0–2, backbone check), `APPENDIX_RUNGS` (1–3), `PAPER_RUNGS` (2, 3).
- `src/evaluate.py`: `run_toy` (fit, truth, quantiles, region flags; one parquet per (method id, rung, $n$) in `outputs/raw/toy/<method id>/`).

**Adapters**
- `src/adapters/`: `hgp.py`, `tabiclv2.py`, `tabud.py`, and `base.py` (`UQOutput`, `gaussian_members`). `tabud.py` uses experiment1's `tabud.inference.TabUDRegressor`.
- Not written yet: `decicl.py`, `kumol_epi.py`.
- TabUD has one method id per checkpoint choice, `tabud_<tag>` (`evaluate.tabud_method`):
  - `--checkpoint bestA | bestB | bestA_p1 | bestB_p1`: the best checkpoints on WP2's validation bank so far, in the p = 0 / p = 1 cell (`tabud.inference.best_by_validation`);
  - `--checkpoint PATH_A [PATH_E] --tag NAME`: explicit files under RUNS_ROOT.
- Outputs record the exact checkpoint files, and reuse with other checkpoints is refused (`--overwrite`).

**Run order and figures**
- Run order: `00_curate_toy` → `00b_validate_estimators`, `00c_validate_adapters` → `01_toy --method hgp` → `00a_backbone_check`. Criterion 1 of `00a` reads the GP's outputs; `00a` gates rungs 0–2 and draws all four.
- Figures land in `outputs/figures/toy/`, tables in `outputs/tables/`. `01_toy --paper-figure [--rung 2 3]` draws the 2×4 paper figures from saved outputs only; models without outputs are drawn "(pending)" with `--allow-missing`.
- `run_toy` reuses any existing parquet. After changing a toy or method constant, move the old outputs to a `v<k>/` subfolder inside `outputs/archive` or pass `--overwrite`.

**T2 heatmap**
- `configs/heatmap.yaml` (grid, distributions, floor; frozen; `n_toys` 20 for every model).
- `src/heatmap.py` (`ProbeToy`, `Cell` with the adapters' task interface, `cell_values`).
- `evaluate.run_heatmap_cell` (one parquet per (method id, toy, cell) in `outputs/raw/heatmap/<method id>/`).
- Run order: `00d_validate_heatmap` (generator gate; draws `outputs/figures/heatmap/toy_functions/`) → `02_heatmap --method hgp` (`--array=0-499`, one cell = one NUTS fit per task) and `02_heatmap --method tabud --checkpoint ...` → `02_heatmap --figures-only` (`<method id>.png`, `all_models.png`, `paper_E.png`).

**T3–T6**
- The target modules (`datasets.py`, `prr.py`, `active_learning.py`, `retrieval.py`, scripts `03`–`06`, configs `beyondarena.yaml`, `al.yaml`, `retrieval.yaml`) are listed in protocol §1; none exists yet.

## Current task

The T1/T2 code follows the protocol, including toy rung 3, the 2×4 paper figures, the 20-toy GP heatmap and `paper_E`. The gates whose code changed need a rerun before any new fit: `00_curate_toy`, `00b`, `00c`, `00d`. Existing outputs:
- the GP: toy rungs 0–2, heatmap toys 0–9;
- TabUD `bestA` / `bestA_p1`: toy rungs 0–2, heatmap 20 toys.

The first-round TabUD outputs (`tabud_v1A1`) and the old 10-toy matched heatmap figures are in `outputs/archive/v2/`.

Next (root `CLAUDE.md`, "Pending work"):
1. the Dec-ICL and KumoL-Epi adapters (protocol §13 items 7–8);
2. the T1/T2 reruns with all models;
3. the BeyondArena datasets and splits, then T3/T4, T5 and T6 (items 10–13).

## Waiting on

- Dec-ICL and KumoL-Epi code and checkpoints, to be installed. Until then, the adapters can be written against protocol §5.4–§5.5 and unit-tested on synthetic native outputs.
- WP2's four candidates (arm A from the finished A job; arm B after its 18 jobs) for the TabUD rows of T3, and the final model for the other tests.
