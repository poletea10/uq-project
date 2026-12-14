# experiment1_uq_heads — WP1–WP2 of TabUD (prior, heads, training)

Train two scalar heads (Â aleatoric, Ê_dir epistemic) on top of the frozen TabICLv2 regressor, with exact replicate targets from the observed-cut prior. Two specs live in this folder; read the relevant one before writing code. Where they disagree, `training_design.md` wins on *what* is trained and `training_protocol.md` wins on *how* it is built and run. `../TabUD_research_proposal.md` (§2 WP1, §3 WP2) outranks both: on a contradiction with it, stop and ask (root `CLAUDE.md`). The evaluation that consumes the trained heads (WP3) is `../experiment0_baseline/evaluation_protocol.md`.

## `training_design.md` — what is trained

- **Architecture and loss:**
  - §1 heads: softplus scalars on $h_*$, and the link to DEUP's stationarizing features;
  - §2 targets: raw squared error and replicates;
  - §3 loss: p in {0, 1}, c = 0.1;
  - §4 connecting heads to the backbone: the two arms, **A** (MLP trunks on $h_*$) and **B** (trainable fork of the last 2 blocks + LN).
- **Training procedure and job layout:**
  - §0 what is kept from TabICLv2's training;
  - §1 task construction: observed-cut prior, fixed sizes, pipeline, query-type mixture with thinned regions, duplicates, filtering, §1.5 the stage-1 subsampled pass, §1.6 the carved and iid priors;
  - §2 curriculum, batch and optimization;
  - §3 validation: the bank and what it showed, the ceiling of the epistemic skill, logged metrics, best-per-head checkpoints;
  - §4 sweeps, seeds and selection: LRs from validation, the final model from T3, the ablation on T2–T5;
  - §5 job layout and the shared-forward saving;
  - §6 defaults at a glance.

## `training_protocol.md` — how it is built and run

- §1 code organisation: import tabicl, never edit it; hooks instead of patches; file layout.
- §2 storage: heavy outputs on the group disk.
- §3 order of work: nine steps, each with a gate, and the accepted deviations.
- §4 unit tests per step, as `scripts/00{a..e}_test_*.py` OK/FAIL gate scripts (no pytest).
- §5 split figures.
- §6 smoke runs before long jobs.
- §7 wandb logging: key names, both weightings.
- §8 reading the curves: reference lines, rules of thumb, red flags.
- §9 launch plan, selection, export.

## tabicl version

`external/tabicl` is pinned at commit `0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3`, clean working tree (no local patches). Record any patch to tabicl here (protocol §1.1).

## Layout notes

- `tabud` is editable-installed in `uq-iltm-bio` (`pip install -e experiment1_uq_heads --no-deps`). experiment0's TabUD adapter imports `tabud.inference`.
- `outputs` is a symlink to the group-disk root `/private/groups/ioannidislab/UQ_decoupling_exp_new/` (protocol §2). Every path lives in `src/tabud/paths.py` (`ROOT`, `RUNS_ROOT`, `LOG_DIR`), and every `scripts/*.sh` logs to `ROOT/slurm_logs/`. SLURM job names start with `tr_`.
- Validation bank: `ROOT/val_bank_v2/` (seed `VAL_BANK_SEED = 20261116`). The smoke bank (code tests only) is `ROOT/val_bank_v2_smoke/`.
- The first training round's runs (`/private/groups/ioannidislab/UQ_decoupling_exp/`) and code (`/private/groups/ioannidislab/UQ_project_v1`) are archived, read-only, and not loaded by this code (root `CLAUDE.md`).

## What the code does

**Prior** (`prior/_dataset.py`, `prior/_split.py`, `CutGraphConfig.thin_*`)
- Each carved region (tail, hole) is independently empty with probability 0.5, else thinned: rho log-uniform in [0.05, 0.2] of its non-query rows go back to the context, at least one row.
- Sizes are drawn before generation, and `TaskShape.P` includes the returned rows.
- Six query types, with codes iid 0, hole 1, extrapolation 2, duplicate 3, hole_thinned 4, extrapolation_thinned 5.
- `prior_config("iid")` = query_mix (1, 0, 0) and no duplicates (P = N).
- Stage 1: every group carries a subsampled pass in `UQBatch.sub` (one n' log-uniform in [64, n_ctx] per group; streams `STREAM_SUB_SIZE` / `STREAM_SUB_ROWS`). `UQBatch.passes` lists the forwards.

**Bank** (`prior/_bank.py`, `01_make_val_bank.py`)
- Small bins are N uniform in 256–1,024 at exactly 80% context (`int(0.8 N)`); the medium / large bins follow the stage-3 rule (79–81%).
- Thinning records are kept per task.
- `manifest["loss_c"]` = c, **fixed at 0.1** (`_bank.LOSS_C`). The user decided this after seeing the bank's e(q) quantiles: the median, 0.013, falls in the gap of a bimodal e(q) and would let the deterministic tasks dominate the p = 1 loss. `--loss-c` rewrites only the manifest and the reference lines.
- The manifest also holds `e_q_quantiles` and the reference lines for both weightings (`ref/w...` keys).

**Model** (`model/_heads.py`, `model/_backbone.py`)
- Arms A and B only; `HeadPair(arm, lr, seed, p)`; A pair ids `A_lr<LR>_p<P>`.
- The init is the same for every LR and p and shared by A and B (`INIT_KEY`).

**Training** (`train/`)
- Steps 30,000 / 8,000 / 1,200; the full bank is evaluated every 5,000 / 4,000 / 600 stage steps (ten validations).
- Head LR {3e-4, 1e-3, 3e-3}, fork LR {1e-5, 3e-5, 1e-4}.
- Flags: `--p` (A: list, default 0 1; B: one value), `--prior {carved,iid}`, `--loss_c` (default from the bank manifest).
- The loss is per pair with its own p; stage 1 averages over both passes. A caches h_star on the full bank and the mini-bank once per launch.
- Metrics: weighted `wmse` / `wxmse` / `wskill` next to the unweighted ones. Slices = all + 6 query types + the n bins `n_le256, n_256-512, n_512-1K, n_1K-4K, n_4K-16K, n_16K-60K`. Best checkpoints are tracked per pair under its own weighting.
- Run names: `A_<prior>_seed<S>`, `B_h<H>_f<F>_p<P>_<prior>_seed<S>`. Each stage also writes `last_{train,mini,val}.json`.

**Launchers**
- `train_A.sh <carved|iid> <seed> [flags]` and `train_B.sh <head_lr> <fork_lr> <p> <carved|iid> <seed> [flags]`.
- `04_smoke_A.sh` takes c from the real bank for every stage.

**Inference** (`inference.py`)
- `TabUDRegressor(checkpoint_A, checkpoint_E=None, pair=None)` provides fit / predict / predict_uncertainty (quantiles, median, mean, A, E, e_q in raw y units) on the raw training-mode route, with context-only scaling.
- `BEST` is empty until the selection; `from_best(arm)` reads it.
- `best_by_validation(arm, p, prior, seed)` / `from_validation` apply protocol §9.2 step 1 to every run's `best_index.json` under `RUNS_ROOT` at call time: A per head, B as a whole with each head's MSE relative to A's.
- experiment0 runs it as `--checkpoint bestA | bestB | bestA_p1 | bestB_p1`, or any checkpoint under `RUNS_ROOT` by path.

**Export:** `scripts/05_export_runs.sh` writes the val, train, reference and runs CSVs plus a README data dictionary (protocol §9.3) to `ROOT/audits/export/`.

Choices made while writing the code that the specs record:
- In the subsampled pass, a thinned region whose returned rows were all dropped is labelled empty, and a duplicate whose source was dropped takes its source row's type (iid, or its region's type).
- p = 1 pairs start at the weighted mean target (the best constant under their loss). Weighted metrics are count-normalized (mean of w x, the form of the loss).
- The iid prior draws the same task distribution as the carved one, not the same tasks: removing the carving changes P and the shape's RNG draws.

### Gate results and accepted deviations

- `00c`, `03` (figures checked by the user), `00d` and `00e` pass. `00a`, `00b` and `00f` pass on the code they cover.
- `01b`: everything passes except the PPD-sanity ratio of the medium bin, 1.255 against the 1.25 limit (CI [1.09, 1.44]). The user accepted it: it is within sampling noise, and the cut is harder than graph_scm at small / medium N and easier at large N.
- **`02` throughput: two accepted deviations (user's decision).** At the training setting of 32 workers:
  - **Stage 2 is mildly prior-bound.** The prior takes 5.73 s/step against the backbone's 5.17 s/step (ratio 1.11, gate 0.8). A 32-task step has only 32 single-task items, and the heavy-tailed task cost holds the step back. Cost: stage 2 runs at the prior's pace, about 12.7 h instead of about 11.5 h for an A job.
  - **Stage 3 misses only the 0.8 margin:** ratio 0.90, still GPU-bound.
  - Stage 1 passes (ratio about 0.86 sustained): the subsampled pass doubles the GPU work per step.
- The stage-1 rejection rate (30.6%) sits slightly above the difficulty-match gate's 30% bound. This is a documented deviation (design Training §1).
- `04` smoke run: passed. The overfit batch is chosen by its A targets, since a noisy task can have t_A = 0 at every query.
- After the rename of the package to `tabud`, rerun the CPU gates `00a`, `00b`, `00c` and `00e` once as an import check.

### Reading the A job's curves

- `train/xmse_*` and the `mini/` / `val/` `mse`, `xmse` and `skill` keys are UNWEIGHTED for every pair, so p = 0 and p = 1 pairs compare fairly on them. `wmse` / `wxmse` / `wskill` are the weighted versions, also logged for every pair. Only `train/loss*` uses each pair's own p, so it is not comparable across p.
- Stage-1 training xMSE pools both passes, and the subsampled pass (contexts down to 64 rows) has larger errors. Compare per n bin (`train/xmse_*/<n bin>`), not the pooled value.

## Current task

The A job `A_carved_seed0` has finished all three stages. Next is protocol §9.2 step 1 for arm A: the LR per (p, prior) cell from validation (`best_by_validation`).

## Waiting on

- **Arm B (18 jobs) is deferred** until the WP3 tests are written and their baselines run (user's decision; protocol §9.1). The code and `train_B.sh` are ready. There is no B gate beyond the startup checks in each job (`preflight`, `check_first_batch`).
- After B: the four candidates go to WP3, where T3 chooses the final model (design Training §4). Then come seeds 1–2 and the iid prior for the winners.

## Gotchas (found while building; still valid)

- In v2's `NumericalConverter` (`use_corrected_num_converters=False`) the returned column is a view of the node slice, which is then overwritten with the write-back. So the observed numerical column *is* the warped write-back.
- Nodes pruned by tabicl are never fitted (they have no `converters_`); only feature-hosting nodes are guaranteed fitted.
- Bit-identical tasks across processes need the same torch intra-op thread count (1 in DataLoader workers).
- An X-graph latent can be NaN while its observed column is finite (e.g. a category index from argmin); its center then reaches the target graph. Non-finite target-graph inputs reject the task (`non_finite_x`). Never guard with `torch.equal` on tensors that may hold NaN (NaN != NaN); use the bitwise `_same_bits`.
- Replicates must be R separate passes over the same rows, never one pass over tiled rows. float32 round-off depends on a row's position in the batch, and tree splits / argmins amplify it into spurious replicate spread (up to 0.2 std(y) on deterministic tasks).
- A non-finite replicate is only seen after acceptance. `RejectionLog.revoke("non_finite_replicate", ...)` turns the task into a rejection, and the caller draws a new one (done in `00f` and in the dataset).
- About 60% of accepted tasks are exactly deterministic (no private root reaches y, so t_A ≡ 0). The `00b` tests that need noise pick a noisy task explicitly (`noisy_task`).
- tabicl turns FlashAttention-3 (fp16 attention) on whenever `flash_attn_interface` imports. It is not installed in uq-iltm-bio (and is Hopper-only), and `attention_ctx` forces it off anyway, so every forward is fp32 SDPA (TabICLv2's `--dtype float32`), with cuDNN SDPA excluded as in tabicl's trainer.
- The backbone checkpoint loads from `/private/groups/ioannidislab/ajaras/tabicl-dev/tabicl-regressor-v2-20260212.ckpt` (`DEFAULT_BACKBONE`). The protocol §2 copy under `<root>/backbone/` was never made.
- The bank's e(q) recomputed on another device differs by float32 round-off (a few 1e-6 absolute, up to about 3e-4 relative at queries with tiny e(q)). So `BankEvaluator` checks e(q) against each task's mean e(q) (1e-3), not per query; on the A5500 it is bit-equal.
- User's decisions kept from the build: one SLURM job per run runs stages 1 → 2 → 3, and a resubmitted job skips finished stages and resumes the current one. Gradients are clipped per head in A (`--clip_per head`) and jointly for fork + heads in B. The output bias is initialised from the first batch (`--init_bias warmup`). B's fork LR scales across stages by the same /8, /40 ratios as the head LR.
