# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview
Experimental work for **TabUD**: a tabular foundation model built on TabICLv2 whose predictive uncertainty is decomposed into aleatoric and context-epistemic components by two heads supervised directly from the synthetic prior's generator (Direct Epistemic Uncertainty Prediction for in-context learning). The decomposition is then evaluated against closed-form truth and on real data, and used to guide data selection (active learning, epistemic-guided context retrieval).

The authoritative source for design rationale, the Work-Package structure and all mathematical definitions is `TabUD_research_proposal.md` at the repo root. Read it whenever a design decision, a symbol's meaning, or a proposal section number comes up. Key sections:
- §2 **WP1**, decomposition rule and prior: the score decomposition, its unbiased replicate estimators, the supervision targets, and the observed-cut prior.
- §3 **WP2**, architecture and training: the heads, the loss, the two arms, the training procedure and learning-rate selection.
- §4 **WP3**, evaluation and ablation study: the tests T1–T6, the models and their converters, the final model and the ablation.
- §5 cross-cutting: open items and risks.
- §6 expected conclusions and further work.

WP0 (design and documentation) and WP4 (thesis report and paper) have no section. Parts of the project that are still undecided are marked **TBD**.

Whenever a sub-folder's design document (`experiment1_uq_heads/training_design.md`, `training_protocol.md`, `experiment0_baseline/evaluation_protocol.md`) contradicts `TabUD_research_proposal.md`, do not act on any decision; ask the user which action to take. The action taken then updates the document that contradicts it.

| Work package | Folder | Specs |
|---|---|---|
| WP1–WP2 (prior, heads, training) | `experiment1_uq_heads/` | `training_design.md` (what is trained), `training_protocol.md` (how it is built and run) |
| WP3 (evaluation and ablation) | `experiment0_baseline/` | `evaluation_protocol.md` |

**First training round (archived).** An earlier training round (arms A1/A2/B, no thinned regions, no subsampled pass) is archived. Its code is in `/private/groups/ioannidislab/UQ_project_v1`, frozen at commit `c1ed503d0a269051724ee61485862b96472eee45`, together with `iLTMv2_transfer_guide.md` (how it compares with the current design) and `legacy_notes.md` (its selected checkpoints and results). Its runs are in `/private/groups/ioannidislab/UQ_decoupling_exp/`. Read them, never write to them. Its checkpoints are **not** an evaluation option: this repository neither loads nor evaluates them, and the TabUD adapter refuses checkpoints outside the current runs folder. The project was called iLTMv2 at the time, which is why the conda env is still `uq-iltm-bio`.

## Current state
- **WP1–WP2.** The code, gates and validation bank are done. The A job `A_carved_seed0` (6 head pairs, wandb project `TabUD`) has **finished** all three stages. Training outputs live in `/private/groups/ioannidislab/UQ_decoupling_exp_new/` (through `experiment1_uq_heads/outputs`; paths in `tabud/paths.py`).
- **WP3.**
  - The T1 (toy set, rungs 0–3) and T2 (error heatmap) code follows `evaluation_protocol.md`.
  - Gates `00`–`00d` are written.
  - Outputs exist for the heteroscedastic GP (toy rungs 0–2; heatmap toys 0–9) and for TabUD's `bestA` / `bestA_p1` (toy rungs 0–2, heatmap), and are reused by the reruns. Outputs made with first-round weights are in `experiment0_baseline/outputs/archive/v2/`.
  - The Dec-ICL and KumoL-Epi adapters and T3–T6 are not written yet.

## Pending work
In roughly this order. Keep this list current as items are done.
1. **WP2: learning-rate selection for arm A** from the finished A job (proposal §3.8; `training_protocol.md` §9.2 step 1). Pick the LR per (p, prior) cell from validation (`tabud.inference.best_by_validation`). Record the four candidates in `tabud.inference.BEST` once B is done too.
2. **WP2: train arm B.** The 18 jobs `B_h<H>_f<F>_p<P>_carved_seed0` (`training_protocol.md` §9.1, `train_B.sh`); about 1,000 GPU-hours. In the first hours, watch `B/train/fork_dist_from_init` at the higher fork LRs and the `n_le256` / `n_256-512` slices (protocol §8).
3. **Install the baselines.**
   - Get the code and checkpoints of DecoupledPFN (Dec-ICL; Bergna et al., 2026) and EpICL (KumoL-Epi = Kumo Tabular-L marginals with the EpICL copula; Braun et al., 2026, `https://github.com/ElSacho/EpICL`). Use their own environments if they clash with `uq-iltm-bio`, with a parquet hand-off.
   - Write `experiment0_baseline/src/adapters/decicl.py` and `kumol_epi.py` and their `00c` cases (`evaluation_protocol.md` §5.4, §5.5, §12 gotcha 2).
   - Add both to `evaluate.TOY_FAMILIES` and `configs/methods.yaml`.
   - Resolve their output formats in the released code (open item).
4. **Rerun T1 and T2 with all models.**
   - First rerun the gates whose code changed: `00_curate_toy`, `00b`, `00c`, `00d`.
   - Then run:
     - the heteroscedastic GP: toy rung 3, and heatmap toys 10–19 (`02_heatmap.sh --array=0-499` skips finished cells);
     - the TabICLv2 backbone check (`00a`, now including rung 3, which is drawn but not gated);
     - the TabUD candidates;
     - Dec-ICL and KumoL-Epi.
   - Then draw the figures: the 2×4 paper figures (`01_toy.py --paper-figure --rung 2 3`), the appendix figures (rungs 1–3), and the heatmaps (`02_heatmap.py --figures-only`, including `paper_E`).
5. **Write and run T3–T6** (`evaluation_protocol.md` §6–§10, order of work §13):
   - the BeyondArena datasets and stored splits (`datasets.py`, `configs/beyondarena.yaml`; the 31 / 16 dataset list is an open item);
   - T3 epistemic-ranking PRR, all three models (`prr.py`, `03_prr_epistemic`);
   - T4 forecast-error-ranking PRR, TabUD (`04_prr_forecast`);
   - T5 active learning, both budgets and five rules (`active_learning.py`, `05_active_learning`, `configs/al.yaml`);
   - T6 context retrieval, resolution check first (`retrieval.py`, `06_retrieval`, `configs/retrieval.yaml`).
6. **Choose the final model with T3** (proposal §4.11). The four candidates are arms A and B at p = 0 and p = 1. The final model is the one with the highest PRR of Ê_dir averaged over datasets, and it runs on every test.
7. **Ablation study and seeds** (proposal §4.11).
   - Train seeds 1–2 and the i.i.d.-prior jobs for the winning configurations (`train_A.sh` / `train_B.sh` with `iid`).
   - Compare the final model with the other p, the other arm and the i.i.d. prior on T2–T5.
8. **Open items** (proposal §5):
   - kill criteria per work package;
   - the use of the amortization error r̂ (§3.5);
   - real-data fine-tuning and its ordering;
   - the model-selection-on-T3 caveat;
   - the validation bank's coverage of small contexts.
9. **WP4:** thesis report, presentation slides, paper draft.

## Environment
- Conda environment: `uq-iltm-bio` (activate before running anything). The env spec is NOT `../environment.full.yml` at the outer repo root; no .yml file exists for this env yet.
- `tabicl` and `ud4pfn-B017` are NOT installed from PyPI/conda. They are editable installs (`pip install -e .`) of clones under `external/tabicl/` and `external/ud4pfn-B017/`, so source changes take effect immediately with no reinstall. Do **not** edit `external/tabicl`: the TabICLv2 PPD must stay bit-identical for training and evaluation. Read internals via hooks/subclasses in `tabud` instead, and record any truly unavoidable patch in `experiment1_uq_heads/CLAUDE.md` (`training_protocol.md` §1.1). If an import fails, re-run `pip install -e external/tabicl` / `pip install -e external/ud4pfn-B017` from this directory. UD4PFN is installed but unused. The training package `tabud` is installed the same way (`pip install -e experiment1_uq_heads --no-deps`).
- The heteroscedastic GP (PyMC with the numpyro backend) runs in `uq-iltm-bio` too; its dependencies are already installed there.
- `transformers` is pip-installed in `uq-iltm-bio` only because `tabicl.train._optim` (tabicl's `get_scheduler`, reused by the trainers) imports its LR schedules. `huggingface-hub` is held at 1.x (`>=1.31,<2`): transformers 5 needs `>=1.31`, and the installed `tabpfn` needs `<2`.
- `external/tabicl/` is the real, full-scale TabICLv2 repo. Prior code lives in `external/tabicl/src/tabicl/prior/` (`_mlp_scm.py`, `_tree_scm.py`, `_graph_scm.py`, `_hp_sampling.py`, `_dataset.py`, `graph_lib/`).
  - Both released TabICLv2 checkpoints were pretrained exclusively on the graph-based SCM prior (`graph_scm`). So `tabicl.prior.graph_lib`, used directly via `RandomDataset`/`RandomGraphFunction`, is the generator the training builds on. See the abduction rule below for why exact replicates need the observed-cut variant of it.
  - `tabicl.prior.MLPSCM` / `tabicl.prior.TreeSCM` are TabICLv1's prior. No v2 checkpoint was trained on them, so they are **not used** in this project.
- **`libstdc++` ABI mismatch gotcha:** importing `tabicl` fails under plain `conda activate uq-iltm-bio` with `ImportError: ... CXXABI_1.3.15' not found`. `tabicl` pulls in `sklearn` → `scipy.spatial`; the cluster's system `libstdc++.so.6` only provides up to `CXXABI_1.3.13`, but this env's compiled scipy/sklearn wheels need `1.3.15`, which only exists in the env's own bundled `libstdc++`. This reproduces both on the login node and inside SLURM jobs. Fix: right after `conda activate uq-iltm-bio`, prepend the env's lib dir before importing anything: `export LD_LIBRARY_PATH="/private/groups/ioannidislab/ajaras/conda_envs/uq-iltm-bio/lib:$LD_LIBRARY_PATH"`.

## The abduction rule (why the generator choice matters)
Exact conditional replication requires sampling the **abduction posterior** `p_θ(U | Φ_θ(U) = x)` over the randomness `U` shared between `X` and `y`, then pushing it forward with fresh target-side noise. For arbitrary nonlinear `graph_scm` graphs this may be computationally difficult or may not admit a convenient closed form.

Having the observed features **d-separate `y` from the remaining randomness** makes the posterior equal to the prior, so the abduction step disappears. That is a simple and sufficient route to exactness. It is sufficient, not necessary: linear-Gaussian shared paths, invertible width-preserving `Φ_θ`, and discrete `X` are also tractable.

**What this means in practice.** The unmodified graph prior does not d-separate `y`: `x` and `y` share ancestors by construction, and node functions are dense or semi-dense maps that blend every input coordinate into every output coordinate. So exact replicates require the **observed-cut prior** (proposal §2.6):
1. Generate `X` with the unmodified generator.
2. Produce `y` from a second, `graph_scm`-style target graph whose X-input nodes take the observed `X` as their parent value, plus its own private noise roots (the only randomness).
3. Replicates = hold `X`, redraw the private roots, re-run the target branch.

When adding a generator or a sampling path, check this before building on it.

**Graph-prior generator gotchas:**
- **As shipped, a second call to the graph function is a different τ.** `RandomNodeFunction._transform` re-draws the root point law (`RandomPoints.sample` rebuilds its `RandomFunction` and re-picks the base-point family every call), the per-node feature-importance weights, the `node_importance` scalar, and the noise σ if enabled. Cache all of these in `_fit` so only the root base points and the softmax draws are redrawn. This is done by subclassing in `tabud/prior/_cached_graph.py` (`CachedNodeFunction`, `CachedGraphFunction`, `RootPointLaw`), not by patching tabicl. It is a **prerequisite** for any replicate scheme, and without it any pool assembled from more than one call is silently invalid.
- **`PriorConfig.ensure_iid` defaults to `False`.** Set it to `True`. Otherwise `Standardize`, `RandomRescale`, `KumaraswamyWarping` and `CategoricalNeighborDiscretizer` are fit on the same rows they transform, so rows are not conditionally i.i.d. given τ.
- **Never run the replicate construction on an unmodified graph task.** With node noise off there is nothing downstream of `x` to redraw, so freezing root draws gives `ỹ ≡ y` (target silently zero); freezing only the feature-ancestor dims under-reports it instead. The construction is valid only on the observed-cut prior: enforce this with an assert that `X` is bit-identical across replicates.
- `add_gaussian_noise` is `False` in every v2 recipe; all aleatoric spread in the shipped prior is omitted-variable uncertainty.
- `RandomDataset.sample` iterates a Python `set`, so runs need `PYTHONHASHSEED=0` or the same seed gives different tasks.

## Running things on the cluster (SLURM)
This is a shared SLURM cluster (`phoenix-*` nodes). Do not run anything compute-heavy (model imports, tree/xgboost fits, training) directly in an interactive shell: the login/dev node has no guaranteed compute, and shells there can hang indefinitely on things like `import sklearn`. Submit a batch job instead, even for quick sanity checks.

- Partitions (`sinfo`): `short` (1h, default), `medium` (12h), `long` (14d), `gpu` (7d, needs `--gres=gpu:...`), `high_priority` (7d). For a quick CPU-only check, use `short`: it queues fastest since it asks for the least.
- Minimal ad-hoc test job pattern, for when Claude wants to run small test jobs (adapt `--time`/`--mem`/`--cpus-per-task` to the job):
  ```bash
  #!/bin/bash
  #SBATCH --job-name=my_check
  #SBATCH --partition=short
  #SBATCH --time=00:05:00
  #SBATCH --mem=4G
  #SBATCH --cpus-per-task=2
  #SBATCH --output=/private/home/ajaras/iLTM-bio/UQ_project/slurm_logs/my_check_%j.out
  #SBATCH --error=/private/home/ajaras/iLTM-bio/UQ_project/slurm_logs/my_check_%j.err

  eval "$(conda shell.bash hook)"
  conda activate uq-iltm-bio
  export LD_LIBRARY_PATH="/private/groups/ioannidislab/ajaras/conda_envs/uq-iltm-bio/lib:$LD_LIBRARY_PATH"
  cd /private/home/ajaras/iLTM-bio/UQ_project
  python -c "..."
  ```
  Submit with `sbatch script.sh` (prints `Submitted batch job <ID>`); check with `squeue -j <ID>`; logs land in `slurm_logs/`.
- Check scripts (the `00*_` convention) are run by the user, and their logs go to the corresponding experiment's outputs. The script above is only for when Claude wants to test something fast.
- The outer repo's own SLURM scripts live in `../sbatch/` (`train_iltm.sh`, `test_gpu.sh`, etc.) and mostly activate a *different* env (`iltm-bio-dev`) for the outer TabularMaestro/TabBioGen projects. Don't copy that env name into UQ_project jobs; UQ_project uses `uq-iltm-bio`.
- Each experiment's `scripts/*.sh` follows the same pattern, except for where the logs go:
  - experiment0: `experiment0_baseline/outputs/logs/<name>_%j.{out,err}`;
  - experiment1: `/private/groups/ioannidislab/UQ_decoupling_exp_new/slurm_logs/`.

  The `.sh` wrappers `cd` to this directory and forward their arguments to the matching `.py`, e.g. `sbatch experiment0_baseline/scripts/01_toy.sh --method hgp`. Run a single validation gate or unit test the same way, by submitting its `.sh` wrapper (e.g. `sbatch experiment0_baseline/scripts/00b_validate_estimators.sh`), then read the OK/FAIL lines in its log file. SLURM job names start with `ev_` (evaluation, experiment0) or `tr_` (training, experiment1).
- Beyond the minimal pattern, every experiment `.sh` also exports `PYTHONHASHSEED=0` (see the graph-prior gotcha above).
  - **PyMC/numpyro jobs.** The heteroscedastic-GP jobs (`01_toy.sh`, `02_heatmap.sh`) also set:
    - `JAX_PLATFORMS=cpu`;
    - `XLA_FLAGS="--xla_force_host_platform_device_count=2"`, one numpyro chain per host device, matching `chains` in `configs/methods.yaml`;
    - a per-job `PYTENSOR_FLAGS="compiledir=/tmp/pytensor_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"`, so concurrent array tasks don't collide on PyTensor's compile cache.

    Copy these when writing a new PyMC/numpyro job.
  - **experiment1 wrappers** also export `TMPDIR=/tmp`, because multiprocessing/joblib temp dirs can't be cleaned up on NFS.
  - **Array jobs** log to `<name>_%A_%a.{out,err}`.
- For wandb, set `NETRC=~/.wandb_uq/netrc`, because `~/.netrc` on this shared login holds another account's wandb key.

## Repo conventions
Each experiment is a top-level folder (`experimentN_name/`) containing:
- `CLAUDE.md`: that experiment's own description, status, method and gotchas. **Read it before working in that folder**, and keep its status sections (`## Current task`, `## Waiting on`) current, together with the root `## Pending work` list.
- `scripts/`: numbered entry points as `NN_name.py` + `NN_name.sh` (SLURM wrapper) pairs. experiment1 also has the `train_A.sh` / `train_B.sh` training launchers, which run stages 1 → 2 → 3 in one job.
  - Scripts run from this directory.
  - How they import the experiment's code depends on its `src/`:
    - experiment0's `src/` is a flat module folder: scripts put it on `sys.path` and import modules flat (`import evaluate as ev`).
    - experiment1's `src/tabud/` is an editable-installed package (`pip install -e experiment1_uq_heads`), imported as `tabud.*` from its own scripts and from experiment0 (e.g. `tabud.inference` for the TabUD adapter `adapters/tabud.py`). Put code that another experiment must import in such a package.
  - `00*` scripts are validation gates that must pass before the measurement scripts (`01_*`, …) are run.
  - Unit tests are plain scripts in the same series (e.g. `00b_validate_estimators.py`, `00c_validate_adapters.py`): bare checks that print OK/FAIL per case and exit non-zero on any failure. pytest is not installed in `uq-iltm-bio`.
- `src/`: the experiment's own Python code (generator patches, estimators, normalization, plotting).
- `configs/`: YAML constants, loaded through `src/config.py`, which also defines the output paths. Only experiment0 has one; experiment1's defaults live in code and `training_design.md` Training §6.
  - experiment0 has frozen `protocol.yaml`, `toy_function.yaml`, `toy_rung{0,1,2,3}.yaml` and `heatmap.yaml`, plus `methods.yaml` (per-model settings, incl. the TabICLv2 checkpoint path).
  - The configs of T3–T6 (`beyondarena.yaml`, `al.yaml`, `retrieval.yaml`) do not exist yet.
- `outputs/`: `raw/` (parquet), `figures/`, `tables/`, `logs/` (SLURM output), `archive/v<k>/` (superseded runs). Exception: experiment1 writes its heavy outputs (validation bank, checkpoints, wandb, SLURM logs, audits) to `/private/groups/ioannidislab/UQ_decoupling_exp_new/` (`training_protocol.md` §2), reached through the `experiment1_uq_heads/outputs` symlink.

Shared code across experiments would go in a top-level `common/`, which does not exist yet.

The outer repo (`../`) is a separate, larger iLTM-bio project (TabBioGen, TabularMaestro, `../sbatch/`, `../ckpts/`); UQ_project is self-contained within it.

## Experiments
- `experiment1_uq_heads/`: **WP1–WP2**, the observed-cut prior, the heads and their training. Its thin `CLAUDE.md` holds status and gotchas, plus two specs:
  - `training_design.md` covers *what* is trained: heads, targets, loss, arms, curriculum, sweeps, selection.
  - `training_protocol.md` covers *how* it is built and run: code layout, storage, gated order of work, unit tests, smoke runs, wandb logging, launch plan.

  Where they disagree, design wins on what and protocol on how, and the research proposal outranks both (see the contradiction rule above).

  The heads (Â aleatoric, Ê_dir epistemic) are trained on exact replicate targets on top of the frozen TabICLv2 regressor. There are two arms:
  - **A**: MLP trunks on h_*.
  - **B**: a trainable fork, a copy of the last 2 blocks + LN.

  Sweep: head LR {3e-4, 1e-3, 3e-3}, B fork LR {1e-5, 3e-5, 1e-4}, loss exponent p ∈ {0, 1} (weight floor c = 0.1), steps per stage 30k / 8k / 1.2k. Carved regions are half emptied and half thinned, and stage 1 adds a subsampled context per task. One A job (`A_carved_seed0`, finished) and 18 B jobs (pending). Seeds 1–2 and the i.i.d.-prior ablation run only for the winners.
- `experiment0_baseline/`: **WP3**, the evaluation and ablation study. Its spec is `experiment0_baseline/evaluation_protocol.md`; read it before writing any code there. Its own `CLAUDE.md` is a thin pointer into that protocol, plus the invariants and status that must stay in view on every edit.

  There are six tests:

  | Test | Question | Ground truth | Models |
  |---|---|---|---|
  | T1 toy set | One curated 1-D function, toy rungs 0–3 (rung 3 is the EpICL-style extra rung) | Closed form | All four |
  | T2 error heatmap | Local data density × local noise | Closed form | All four |
  | T3 epistemic-ranking PRR | Does Ê rank the realized CRPS gain from more data? Also chooses TabUD's final model | Realized CRPS gain | Dec-ICL, KumoL-Epi, TabUD |
  | T4 forecast-error-ranking PRR | Does Â+Ê rank the forecast's realized CRPS better than its own spread? | Realized CRPS | TabUD |
  | T5 active learning | Rules: random, k-center, e(q), Ê, Â | Test-set performance | TabUD |
  | T6 context retrieval | Ê-guided vs k-NN | Realized CRPS and RMSE | TabUD |

  "All four" = the heteroscedastic GP, Dec-ICL (Bergna et al., 2026), KumoL-Epi (Braun et al., 2026) and TabUD. TabICLv2 is a total-only reference for the backbone check, not a baseline.

  T1–T3 grade each model against its own forecast. The epistemic truth is the excess CRPS of each model's *own* forecast, so every adapter must return its forecast CDF, not just Â/Ê. T4–T6 are matched comparisons inside TabUD. T3–T6 share the BeyondArena datasets and stored splits. Outputs are standardised to our proper-scoring-rule decomposition conventions, so the models can be compared with ours.

## Common estimators / conventions
- **Project scope is regression / CRPS.** The Brier instantiation (`e = 1 − Σp_k²`, estimator `1{y⁽¹⁾≠y⁽²⁾}`) is identical in form and is stated in the proposal, but is out of scope for the timeline. The log score has no unbiased finite-R estimator, so it is secondary reporting only.
- Aleatoric target (R exact replicates from the observed-cut prior): the unbiased CRPS-entropy `1/(R(R−1)) · Σ_{r<s}|y⁽ʳ⁾−y⁽ˢ⁾|` (R=2 case: `½|y⁽¹⁾−y⁽²⁾|`). R=2 suffices, because the target must be unbiased, not accurate. Higher R values should still be used: convergence is faster, and drawing identical samples is cheap (training R = 16, validation R = 128).
- Divergence target for head 2, from the same replicates: `(1/R) Σ_r S(q_θ, y⁽ʳ⁾) − t_A`, also exactly unbiased.
- On the *unmodified* graph prior, no exact replicates exist (see the abduction rule above). The only ground truth available there is **exact matching on discrete features**, and it is an audit instrument, not a training target. Future designs may use kNN / kernel-smoothed draws as targets. Never clip targets at zero: the point mass at exactly zero is real, and a clip biases it upward.
- Freeze the post-processing chain (reg2cls, scaling, rejection filters) into a `fit`/`apply` pair and apply the **observed dataset's** constants to every replicate; never recompute per replicate. The prior's rejection filters truncate the high-aleatoric tail, so log the empirical distribution of `e(p_τ)`.
