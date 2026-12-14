# Evaluation protocol (WP3)

The evaluation (WP3 of the research proposal) has six tests and trains nothing. The TabUD rows use the checkpoints trained in WP2 (§5.7).

| # | Test | Question | Ground truth | Models | Output |
|---|---|---|---|---|---|
| T1 | **Toy set** (toy rungs 0–3) | *Where* does each model put $\hat A$ and $\hat E$ on one curated 1-D function? | Closed form | Heteroscedastic GP, Dec-ICL, KumoL-Epi, TabUD | One three-row context figure per (model, toy rung 1–3): 12 appendix figures, plus a 2×4 paper figure |
| T2 | **Error heatmap** | Are $\hat A$ and $\hat E$ right across local data density and local noise? | Closed form | Heteroscedastic GP, Dec-ICL, KumoL-Epi, TabUD | Heatmaps: four $\hat E$ panels in the paper, $\hat A$ and $\hat E$ per model in the appendix |
| T3 | **Epistemic-ranking PRR** | Does $\hat E$ say which predictions would improve with more data? | Realized CRPS gain | Dec-ICL, KumoL-Epi, TabUD | Table + curves |
| T4 | **Forecast-error-ranking PRR** | Does $\hat A+\hat E$ rank the forecast's loss better than its own spread? | Realized CRPS | TabUD | Table + curves |
| T5 | **Active learning** | Does picking pool points by $\hat E$ make the forecast improve faster? | Test-set performance | TabUD (rules: random, k-center, $e(q)$, $\hat E$, $\hat A$) | Curves + tables |
| T6 | **Context retrieval** | Does $\hat E$-guided context selection beat k-NN for a given query? | Realized CRPS and RMSE | TabUD | Tables |

**Two groups of tests.**

- **T1–T3 compare the models on the quality of their split.** Each model is graded against its **own** forecast: on T1 and T2 against its own realized excess (§4.1), on T3 against its own gain from more context, with its own oracle ordering. A model with a stronger base forecaster therefore does not win by default. This matters because the baselines sit on different backbones (TabICL for Dec-ICL, Kumo Tabular-L for KumoL-Epi, TabICLv2 for TabUD; §5.1).
- **T4–T6 explore the usefulness of TabUD's split on its own.** Their outcome is a forecast's error, which mixes the base model with the uncertainty signal, so they are run as **matched comparisons** inside TabUD: the same frozen forecast, with rules that differ only in the score they use ($\hat E_{\text{dir}}$ against the total $e(q_\theta)$, plus model-free references). T4 has a second reason to be TabUD-only: for every model whose split is a member-wise projection (§4.3), $\hat A+\hat E=e(q_m)$ by construction, so there is nothing to compare.

T1 and T2 are the visual results: T1 gives the paper's main figure (easy to read, no metric table), and T2 extends its situations to a whole grid of local density and local noise. T3 also selects TabUD's final model (§5.7). T6 is the proof of concept of epistemic-guided context retrieval.

---

## 1. Layout, environments and shared constants

```
experiment0_baseline/
├── CLAUDE.md
├── configs/            # protocol.yaml, toy_function.yaml, toy_rung{0,1,2,3}.yaml, methods.yaml,
│                       # heatmap.yaml (T2), beyondarena.yaml (datasets and splits, T3–T6),
│                       # al.yaml (T5 budgets and rules), retrieval.yaml (T6)
├── src/
│   ├── config.py       # YAML loaders and output paths
│   ├── toy.py          # the curated function f, noise settings, context samplers (T1)
│   ├── heatmap.py      # T2 probe-strip toys: background, strip, cells, shared draws; cell values
│   ├── truth.py        # realized A and E(q_m) in closed form (T1, T2); realized CRPS at an observed y (T3–T6)
│   ├── entropy.py      # e_CRPS kernel, excess kernel, shared t-grid builder
│   ├── forecasts.py    # forecast objects q_m (Gaussian mixture, quantile CDF, copula members): entropy, excess, CRPS
│   ├── adapters/       # base.py (UQOutput), hgp.py, decicl.py, kumol_epi.py, tabiclv2.py, tabud.py
│   ├── evaluate.py     # method registry; per-(rung, n) evaluation of T1
│   ├── datasets.py     # the BeyondArena datasets and their stored splits (T3–T6)
│   ├── prr.py          # rejection curves and PRR (T3, T4)
│   ├── active_learning.py   # T5 loop (both budgets), rules and metrics
│   ├── retrieval.py    # T6 selection rules (random, k-NN, greedy with shortlist)
│   └── figures.py      # three-row context figures and 2×4 paper figure (T1, backbone check), heatmaps (T2),
│                       # rejection curves (T3, T4), learning and relative-error curves (T5)
├── scripts/            # 00_curate_toy, 00a_backbone_check, 00b_validate_estimators, 00c_validate_adapters,
│                       # 00d_validate_heatmap (T2 generator gate),
│                       # 01_toy (--method; --paper-figure --rung {2,3}), 02_heatmap (--method),
│                       # 03_prr_epistemic (--method --dataset), 04_prr_forecast (--method --dataset),
│                       # 05_active_learning (--rule --budget {small,large} --dataset; figures: --include-ahat),
│                       # 06_retrieval (--method --dataset; --resolution-check; --shortlist {fixed,dynamic})
└── outputs/{raw,figures,tables,logs}/
```

**Environments.**

- `uq-iltm-bio` for everything by default, including the heteroscedastic GP (PyMC with the numpyro backend) and TabUD, which runs through WP2's editable-installed `tabud` package.
- Dec-ICL (Bergna et al., 2026) and KumoL-Epi (Braun et al., 2026) get whatever environment their released code needs, with a parquet hand-off if it clashes with `uq-iltm-bio`. Never import a clashing env in-process.

**Shared constants** (`protocol.yaml`, fixed before the first run, never tuned):

| Constant | Value |
|---|---|
| `n_grid` | 64, 256, 1024, 4096 (context sizes; T1 and the backbone check) |
| `S` | 500 posterior samples (heteroscedastic GP) |
| `sigma_floor` | $10^{-6}$. Clip value for every predicted σ (§12, gotcha 3); $\sigma_{\text{floor}}/\sqrt\pi$ is the display floor of log-scale plots |
| `base_seed` | 0. Root of every RNG stream (§11) |

**Recorded deviations from "fixed before the first run".** Two choices were made after first results had been seen. Both have reasons that do not depend on which model wins, and both are stated here once.

1. **`n_grid`.** It was $\{16,64,256,1024\}$ when TabUD's toy figures were first drawn; it is now $\{64,256,1024,4096\}$. The smallest context WP2 trains on is 64 rows, so $n=16$ is outside every head's training range, and $n=4096$ adds a column where the sparse strip holds about 128 points. The context of toy rungs 0, 1 and 2 is drawn once at $n=4096$ and nested; its first 1,024 points equal the earlier draw at $n=1024$ (asserted), so the columns $n\le1024$ do not change.
2. **Toy rung 3 (§2.3).** It was added after the publication of EpICL (Braun et al., 2026), as an extra rung that reproduces the setting of their Fig. 1. This is why it comes last and is the only rung with a different function (the base part of $f$ alone). Toy rungs 0–2 keep the numbering and design they had before it was added.

---

## 2. T1 — Toy set

### 2.1 Purpose

One fixed 1-D function, fixed context draws, three noise settings (toy rungs 0–2), plus an extra EpICL-style rung on the same function without its gap part (toy rung 3). Each model gets one figure per setting, showing along $x$ where it puts aleatoric and epistemic uncertainty against the exact truth. It follows the spirit of the toy figures in DEUP (Lahlou et al., 2023, Fig. 1 and App. E), DecoupledPFN (Bergna et al., 2026, Fig. 1) and EpICL (Braun et al., 2026, Fig. 1), but uses the context-figure layout of §2.6 rather than shaded panels.

It is an illustration, not a grade: a single function cannot support calibration claims. T2 turns the same picture into numbers over many toy functions, and T3 carries the comparison on real data.

### 2.2 The curated function

Everything lives on `x_range` $=[-5,5]$:

$$
y=f(x)+\sigma(x)\,\varepsilon,\qquad \varepsilon\sim\mathcal N(0,1),\qquad f(x)=f_{\text{base}}(x)+f_{\text{gap}}(x).
$$

**Base part.** A low-rank GP (Rasmussen & Williams, 2006; Kang, 2021):

$$
f_{\text{base}}(x)=\sum_{j=1}^{J}\theta_j\,b_j(x),\qquad b_j(x)=\exp\!\Big(-\frac{(x-c_j)^2}{2\ell^2}\Big),\qquad \theta\sim\mathcal N(0,s_\theta^2 I_J).
$$

- $J=28$, bump width $\ell=0.3$, centres evenly spaced on `x_range` padded by $2\ell$.
- $s_\theta$ is set so the prior s.d. of $f_{\text{base}}$, averaged over the range, is `f_std` $=1$.

**Gap part: harder inside the sparse strip.** A second set of *narrow* bumps, windowed so that it exists only inside the sparse strip $[1,4]$:

$$
f_{\text{gap}}(x)=h_{[1,4]}(x)\sum_{k=1}^{K}\eta_k\,\tilde b_k(x),\qquad \tilde b_k(x)=\exp\!\Big(-\frac{(x-\tilde c_k)^2}{2\ell_g^2}\Big),\qquad \eta\sim\mathcal N(0,s_\eta^2 I_K),
$$

$$
h_{[a,b]}(x)=\operatorname{logistic}\!\Big(\frac{x-a}{w}\Big)-\operatorname{logistic}\!\Big(\frac{x-b}{w}\Big).
$$

- $K=10$ centres $\tilde c_k$ evenly spaced on $[1,4]$; narrow width $\ell_g=0.1$ (about $\ell/4$); window edge $w=0.05$.
- $s_\eta$ is set so the prior s.d. of $f_{\text{gap}}$ inside the strip is `gap_std` $=1.25$.

**Why this shape.** The dense regions carry no hint of the gap's higher frequency, so a model that infers smoothness from the data it sees will be confidently wrong in the gap. That is DEUP's point: posterior variance misses misspecification bias, while excess risk includes it (Lahlou et al., 2023, §1). Our epistemic truth is exactly that excess risk (proposal §2.2).

No method can *know* the gap wiggles from an empty region. What can differ is how much uncertainty each method keeps there:

- the GP commits to lengthscales fitted on the smooth strips;
- the PFN-style models average over their prior's function classes.

`gap_std` $=1.25\approx5\sigma_0$ keeps the gap misfit above the noise of toy rung 1 (§2.3).

**Curation.** The seed `toy_seed` is chosen by trial and error, looking at $f$ alone and **never at any model output**: the gap structure must be visible and the curve not obvious. The chosen $f$ also passes three checks:

1. $\max_x|f(x)|\le4$, so that $f$ and its ordinary-noise 90 % band ($\pm1.645\,\sigma_0\approx\pm0.41$) stay inside the fixed $\pm4.5$ y-limits of row 1 of every figure;
2. the s.d. of $f_{\text{gap}}$ over $[1,4]$ is at least 0.5, so the gap structure is visible;
3. the range of $f$ over the noise strip $[-3.5,-1.5]$ is at least 1, so the noise strip is not a flat region.

`00_curate_toy.py` records the chosen seed in `toy_function.yaml` and runs the three checks; from then on the seed is frozen like every other constant. Toy rungs 0–2 use this $f$. Toy rung 3 uses its base part alone, $f_{\text{base}}$, from the same seed (the same $\theta$, without the gap part), so its bump frequency is the same everywhere (§2.3).

### 2.3 The four toy rungs

| Toy rung | Context | $\sigma(x)$ | What it shows |
|---|---|---|---|
| 0 — deterministic | Sparse strip $[1,4]$ | $0$ | Does $\hat E$ rise in the gap with $\hat A\approx0$? $A=0$ exactly: a floor test |
| 1 — homoscedastic | Sparse strip $[1,4]$ | $\sigma_0$ everywhere | Does gap detection survive noisy surroundings? |
| 2 — heteroscedastic strip | Sparse strip $[1,4]$ | $\sigma_0\,e^{\phi_b h_{[-3.5,-1.5]}(x)}$ | Attribution: high $\hat A$ only in the noise strip; $\hat E$ higher in the gap than in the noise strip |
| 3 — EpICL-style (extra; function $f_{\text{base}}$) | Support $[-4,4]$, empty hole $[-1,1]$ | $(x+5)/10$, from 0 at $x=-5$ to 1 at $x=5$ | Does $\hat A$ follow a noise ramp into data-free regions while $\hat E$ rises in the hole and in both extrapolation bands? |

**Toy rungs 0, 1 and 2** use the curated $f$ of §2.2 and share the **same context $x$-positions and the same standard-normal draws $\varepsilon$** (common random numbers), so they differ only in $\sigma(x)$. Fixed constants (`toy_rung{0,1,2}.yaml`):

- $\sigma_0=e^{-0.7-\log 2}\approx0.25$;
- $\phi_b=\log 6$, so the noise strip of toy rung 2 has $\sigma\approx1.5$;
- noise strip $[-3.5,-1.5]$, edge width $w=0.1$.

The noise strip and the sparse strip sit $2.5\approx8\ell$ apart, so the two regions do not bleed into each other.

**Toy rung 3** is an extra rung that reproduces the setting of EpICL's Fig. 1 (Braun et al., 2026): a centred empty hole, no data beyond the support on either side, and noise that starts at 0 and grows with $x$. Its function is $f_{\text{base}}$ of §2.2 alone, from the same seed: the same $\theta$, without the gap part, so the bump frequency is the same everywhere and the rung tests the context geometry and the noise ramp, not the harder gap. Fixed constants (`toy_rung3.yaml`):

- context uniform on $[-4,-1]\cup[1,4]$ (6 units, so about 1.2 times the density of rungs 0, 1 and 2 outside their sparse strip, at equal $n$); no context point in the hole $[-1,1]$ or in the extrapolation bands $[-5,-4]$ and $[4,5]$;
- $\sigma(x)=(x+5)/10$: about 0.05 in the left extrapolation band, 0.4–0.6 in the hole, 0.9–1 in the right extrapolation band;
- its own nested context draw (stream §11); the standard-normal draws $\varepsilon$ are those of the other rungs, matched by index.

**What to expect in toy rung 1.** The *true* gap bump in $E$ is smaller than in toy rung 0, for every model. A mean error $\delta$ costs about $|\delta|$ in CRPS without noise but only about $\delta^2/(2\sigma\sqrt\pi)$ with noise $\sigma\gg|\delta|$. For a single Gaussian forecast with latent s.d. $s$ and noise $\sigma$, the self-reported split is

$$
\hat A=\frac{\sigma}{\sqrt\pi},\qquad \hat E=\frac{\sqrt{s^2+\sigma^2}-\sigma}{\sqrt\pi}\ \xrightarrow{\ \sigma=0\ }\ \frac{s}{\sqrt\pi}.
$$

So a GP's latent s.d. is proportional to the CRPS epistemic term only in the deterministic case; with noise it is compressed. Read each toy rung as "does $\hat E$ follow $E(q_m)$?", never as "does $\hat E$ match toy rung 0?".

**What to expect in toy rung 2.** Under the excess-risk definition $E$ also rises in the noise strip at equal context density. So the noise strip is high-$A$ *and* raised-$E$, not low-$E$. The test is whether $\hat A$ rises only in the noise strip, and whether $\hat E$ rises more in the sparse strip than in the noise strip.

**What to expect in toy rung 3.** $A$ is defined everywhere, including where there is no data, and follows the ramp. The three data-free regions test attribution at three noise levels: in the left extrapolation band almost all of the forecast's spread should be epistemic ($A\approx0$), in the right one both terms are large, and the hole sits in between. Under the excess-risk definition $E$ also grows with $\sigma$ at equal density (roughly $E\propto\sigma/n_{\text{local}}$), so a gentle rise of $E$ across the dense regions is expected, not a defect (as in the noise strip of toy rung 2).

### 2.4 Context and queries

- **Context, toy rungs 0, 1, 2.** $x$ drawn from a piecewise-uniform density on `x_range`: relative density 1 outside $[1,4]$ and `gap_density` $=0.075$ inside. Drawn once at $n=4096$ from the context stream of §11; each $n\in$ `n_grid` uses the first $n$ points (nested contexts). The gap holds about 2 points at $n=64$, 8 at $n=256$, 32 at $n=1024$ and 128 at $n=4096$, where it is still about 13 times sparser than its surroundings.
- **Why this density.** With about 12 points in the gap at $n=1024$, a reviewer could argue that the heteroscedastic GP's "noise" reading of the gap is defensible from the data alone, since 12 scattered points look like noise. With about 32, the wiggles are clearly signal, and "the GP misattributes" becomes unambiguous.
- **Context, toy rung 3.** Uniform on $[-4,-1]\cup[1,4]$, drawn once at $n=4096$ and nested in the same way.
- **Queries.** `n_query` $=200$ points evenly spaced on `x_range`, shared by all toy rungs and models.
- **Truth** (§4.1). Closed form and **exact** for this context: $A=\sigma(x_*)/\sqrt\pi$ and $E(q_m)=\int(F_m-\Phi)^2dt$. There is no realized-task noise, since $f$ and $\sigma$ are known.

### 2.5 Models

| Model | Runs | Notes |
|---|---|---|
| Heteroscedastic GP | ✓ | Adapter §5.3 (validated). Priors deliberately not matched to $f$ |
| Dec-ICL | ✓ | Adapter §5.4. Its training prior (explicit $f$ plus Gaussian noise) is close to this toy |
| KumoL-Epi | ✓ | Adapter §5.5. Toy rung 3 reproduces its own showcase figure (Braun et al., 2026, Fig. 1) |
| TabUD | ✓ | Adapter §5.7: one method id per checkpoint choice, `tabud_<tag>`; the paper figure uses the final model |
| TabICLv2 | backbone check only (§2.7) | Total only |

**Tilts, stated with the results.** The toy function (a smooth $f$ plus Gaussian noise) is closer to the heteroscedastic GP's and Dec-ICL's function classes than to TabUD's prior, and toy rung 3 is KumoL-Epi's own showcase setting, so T1 is, if anything, tilted *towards* the baselines. TabUD is the only model trained on exactly this score-based target; that is the method, not a bias of the test (§2.9).

### 2.6 Figures

**Appendix: one figure per (model, toy rung) for toy rungs 1, 2 and 3, 3 rows × 4 columns: 12 figures.** Columns are $n\in\{64,256,1024,4096\}$. Title: `toy rung k: <method>`. Toy rung 0 is run and its outputs saved (it is the floor test, and its σ clip rates are logged; §12, gotcha 3), but it is drawn in neither the appendix nor the paper.

| Row | Content | Axis |
|---|---|---|
| 1 | Context points; true mean $f$ with true 90 % band $f\pm1.645\,\sigma$; forecast median with forecast 90 % band (5 %–95 % quantiles of $q_m$) | linear |
| 2 | Realized $A$ (blue), $\hat A$ (red) and total $e(q_m)$ (black, dashed) | linear |
| 3 | Realized $E(q_m)$ (blue, **this model's own** excess) and the model's predicted excess $\hat E$ (red) | log, floor $\sigma_{\text{floor}}/\sqrt\pi$; points below it are drawn on the floor |

- Shading: on toy rungs 1 and 2, the sparse strip in purple; on toy rung 2 also the noise strip in orange; on toy rung 3, the three data-free regions (the hole and both extrapolation bands) in purple. There is no shading between $\hat A$ and $e(q_m)$.
- Put a rug of the context $x$-positions on rows 2–3.
- Row 3 carries a small legend naming each model's estimator: **$e(q_m)-\hat A$** for the heteroscedastic GP, Dec-ICL and KumoL-Epi, **the $\hat E_{\text{dir}}$ head** for TabUD. $e(q_\theta)-\hat A$ is not shown for TabUD (it is logged in `extras`, §5.7).
- **Within a toy rung, share the y-limits of each row across the four models' figures**, so they can be compared side by side.
- Row 2 carries $e(q_m)$ so that the split is visible at a glance. For every model whose $\hat E$ is $e_{\text{tot}}-\hat A$ (§4.4), $\hat A\le e(q_m)$, and the vertical gap between the dashed black and the red curves *is* $\hat E$. For TabUD it is not: its two heads are trained separately (§5.7).

**Paper figure: 2 rows × 4 columns.** `01_toy.py --paper-figure --rung k` draws it at $n=1024$, for toy rung 2 and for toy rung 3; both are drawn and one is chosen for the paper at the end (the other can go to the appendix). Columns: heteroscedastic GP, Dec-ICL, KumoL-Epi (labelled "EpICL", the name the reader knows), TabUD.

| Row | Content | Axis |
|---|---|---|
| 1 | As row 1 above: context, true mean and 90 % band, forecast median and 90 % band | linear |
| 2 | All uncertainty curves together: realized $A$ (black, solid), $\hat A$ (red), total $e(q_m)$ (black, dotted), realized $E(q_m)$ (blue, dashed) and $\hat E$ (blue, solid; $e(q_m)-\hat A$ or $\hat E_{\text{dir}}$, as in the legend above) | linear |

- All quantities of row 2 are CRPS entropies or divergences, in units of $y$, so they share one axis. The linear axis hides the low end of $E$ (about $10^{-4}$ to $10^{-2}$), which the appendix figures show on their log axis.
- Each row's y-limits are shared across the four columns; shading and rug as above.
- It is built from the saved outputs only, once all four models have been run. It answers one question: with the same context, where does each model put aleatoric and epistemic uncertainty?

### 2.7 Backbone check (run first)

The toy function is far from the observed-cut prior that TabUD's heads are trained on. Before building figures around TabUD, check that its backbone behaves sensibly on this kind of input. `00a_backbone_check.py` runs TabICLv2 on all toy rungs and all $n$, and draws the same 3×4 layout:

- row 1 as in §2.6;
- row 2: realized $A$, realized expected score $A+E(q_\theta)$, and TabICLv2's total $e(q_\theta)$;
- row 3: realized $E(q_\theta)$.

This doubles as the motivating figure. On toy rung 2, the single total rises in both strips, and nothing in it says which is which.

**Pass criteria**, fixed before running, at every $n\in\{64,256,1024\}$, on toy rungs 0, 1 and 2 (the rungs they were written for; toy rung 3 is drawn but not gated):

1. **Fit.** On every gated toy rung, mean CRPS of TabICLv2 on queries outside both strips is at most $1.5\times$ that of the heteroscedastic GP. CRPS here is the exact expected score $A+E(q_m)$ under the known truth.
2. **Locality.** On toy rung 0, mean $e(q_\theta)$ over sparse-strip queries is at least $2\times$ the mean over queries outside both strips.
3. **Noise.** On toy rung 2 at $n\ge256$, mean $e(q_\theta)$ over the noise strip is at least $2\times$ the mean outside both strips.

The check fails if criterion 1 fails at any $n$, or if criterion 2 or 3 fails at more than one $n$.

### 2.8 Interpretation guide

| Toy rung | Good behaviour | Typical failure |
|---|---|---|
| 0 | $\hat A\approx0$ without relying on the σ clip; $\hat E$ peaks in $[1,4]$ and shrinks with $n$ elsewhere | $\hat E$ too low in the gap (overconfident lengthscale); $\hat A>0$ absorbing misfit |
| 1 | $\hat A$ flat at $\sigma_0/\sqrt\pi$; $\hat E$ follows the (smaller) true gap bump | $\hat A$ rises in the gap (gap read as noise) |
| 2 | $\hat A$ tracks the noise bump only; $\hat E$ higher in the gap than in the noise strip | $\hat A$ smeared across both strips; $\hat E$ highest in the noise strip |
| 3 | $\hat A$ follows the ramp, also through the hole and into both extrapolation bands; $\hat E$ rises in all three data-free regions and shrinks with $n$ in the dense ones | $\hat A$ bulges in the hole or beyond the support (missing data read as noise); $\hat E$ flat beyond the support; $\hat E$ just following the noise ramp |

The realized excess of one function is jagged; a correct $\hat E$ is a smooth curve through it (§4.5). A match in level and shape is the expected good result, not a point-by-point match.

### 2.9 Why the comparison is fair

*The objection.* The baselines' $\hat E$ is $e(q_m)-\hat A$, and $e(q_m)$ is not the forecast's expected score under the true law, $\mathbb E_{Y\sim p_\tau}[S(q_m,Y)]$. So why should $e(q_m)-\hat A$ match the realized excess $E(q_m)=\mathbb E_{Y\sim p_\tau}[S(q_m,Y)]-e(p_\tau)$?

*The answer.* Nobody has the true law at test time, including our head. Every model can only **predict** its excess from $(x_*,D)$. The question is how each one forms that prediction.

1. A Bayesian-style model holds a set of candidate task laws $F_m$ with weights $w_m$: posterior draws for the GP; latent values convolved with the noise model for Dec-ICL; for KumoL-Epi, the laws of $y$ given its mechanism $\psi$ (§5.5). Its forecast is their mixture, $q_m=\sum_m w_mF_m$.
2. The model believes the truth is one of its members, $F_m$ with probability $w_m$. If the truth were $F_m$, the excess would be $\mathbb E_{Y\sim F_m}[S(q_m,Y)]-e(F_m)$.
3. Averaging over its own belief, and using that the expected score is linear in the law of $Y$:

$$
\sum_m w_m\,\mathbb E_{Y\sim F_m}\big[S(q_m,Y)\big]=\mathbb E_{Y\sim q_m}\big[S(q_m,Y)\big]=e(q_m),
\qquad\text{so}\qquad
\sum_m w_m\,d_S(q_m,F_m)=e(q_m)-\hat A .
$$

So $e(q_m)$ is not the forecast's true expected score: it is **the model's own prediction of it**. Likewise $\hat A$ is the model's prediction of the irreducible floor, and $e(q_m)-\hat A$ is exactly the model's prediction of its excess. It is the standard total-minus-aleatoric decomposition (Hofman et al., 2024); for the log score the same identity gives the mutual information used in BALD (Houlsby et al., 2011; Depeweg et al., 2018).

4. *Same target as our head.* If a model's members are the exact posterior over tasks, the identity reads $e(q)-\mathbb E_{\tau\mid D}[e(p_\tau)]=\mathbb E_{\tau\mid D}[d_S(q,p_\tau)]$. The right-hand side is precisely what $\hat E_{\text{dir}}$ converges to under squared error. So both estimators aim at the same quantity, the expected excess given the context, in the same units, and each is graded against its own model's realized excess.
5. *What differs.* The baselines derive the prediction from their own posterior; ours is learned from realized excess (DEUP's idea; Lahlou et al., 2023). When a model's posterior is wrong, its self-predicted excess misses the bias. That gap is the result the figure shows; it is not an artefact of the conversion.

*A worked case.* Members $\mathcal N(\mu_m,\sigma^2)$ with $\mu_m\sim\mathcal N(\bar\mu,s^2)$ give $q=\mathcal N(\bar\mu,s^2+\sigma^2)$, $\hat A=\sigma/\sqrt\pi$ and $e(q)-\hat A=(\sqrt{s^2+\sigma^2}-\sigma)/\sqrt\pi$. Drawing the true mean from $\mathcal N(\bar\mu,s^2)$ and averaging the realized divergence gives the same value.

*Limits, stated in the caption or text:*

- The identity holds on average over tasks consistent with the context. One function cannot show calibration, so T1 is an illustration.
- Dec-ICL's and KumoL-Epi's native splits are variances: $v_{\text{tot}}=v_{\text{epi}}+\hat\sigma^2$ for Dec-ICL (Bergna et al., 2026, App. C.1), $\sigma_t^2=\sigma_e^2+\sigma_a^2$ for KumoL-Epi (Braun et al., 2026, §2.4, App. A.6). A variance cannot be drawn against a CRPS truth, so on T1 and T2 their members are projected as above (§5.4, §5.5). Where only a ranking is needed (T3), their native variances are used in the main table, since those are what the models were built and evaluated with; the projection is the appendix check.
- TabUD is the only model trained on exactly this target. That is the method, not a bias of the test. In the other direction, the toy function is closer to the GP's and Dec-ICL's function classes than to TabUD's prior (§2.5).

---

## 3. T2 — Error heatmap

### 3.1 What it shows

T1 shows a few situations on one function. T2 fills in the whole grid. For every combination of local data density and local noise, it shows whether each model's $\hat A$ and $\hat E$ are too high, right, or too low. The strips of T1 are cells of this grid.

### 3.2 Construction: a probe strip

Each toy function has a fixed background and one strip. The cell sets the strip's local density and local noise, and only queries inside the strip are scored. The surroundings of the strip are the same for every cell of a toy, so a cell's value is not confounded by what lies around it.

| Element | Setting |
|---|---|
| Function | The toy generator's base family on $[-5,5]$ (§2.2: 28 bumps, width 0.3, unit prior s.d.), fresh draw per toy, no gap part |
| Strip | Width 2, position drawn per toy inside $[-4,4]$, edge width 0.1 |
| Background | Per toy, drawn once and kept for all its cells: $n_{\text{bg}}$ context points **in total**, a uniform integer in [64, 1,024], uniform on $[-5,5]$ outside the strip (8–128 points per unit of $x$); noise $\sigma_{\text{bg}}$ log-uniform in [0.05, 0.5] |
| x-axis (cell) | Context points inside the strip: 0, 2, 8, 32, 128 |
| y-axis (cell) | Noise s.d. inside the strip: 0, 0.125, 0.25, 0.5, 1 |
| Queries | 50 evenly spaced points in the strip interior (0.25 away from each edge) |
| Sharing | Within a toy, all 25 cells share the function, the background context and the standard-normal noise draws |
| Toys | 20, the same for every model. The heteroscedastic GP needs one NUTS fit per toy and cell, so 500 fits |

The grid, the distributions and the floor below are fixed before the first run (`heatmap.yaml`) and not tuned afterwards.

**Details** (`src/heatmap.py`). The strip is $[a,a+2]$ with $a$ uniform so that it lies inside $[-4,4]$. So a cell's context holds 64–1,152 points: the toy's background plus the cell's strip points. The densest strip cells (32 and 128 points over 2 units) can be as dense as their surroundings or denser, so the x-axis runs from an empty hole to a strip no sparser than the background. The strip's context points are the first $n$ of one nested uniform draw of 128 points on the strip. A cell with strip noise $s$ has

$$
\sigma(x)=\sigma_{\text{bg}}\,\big(1-h(x)\big)+s\,h(x),
$$

with $h$ the smooth indicator of the strip (§2.2, edge width 0.1), and $y=f(x)+\sigma(x)\,\varepsilon$ with the toy's shared standard-normal draws. So in the $s=0$ row the queries keep a small residual noise near the strip edges (at most about 8 % of $\sigma_{\text{bg}}$ at the outer queries, about $10^{-4}\sigma_{\text{bg}}$ at the centre): the true $A$ there is close to, not exactly, 0, which is what the floor below absorbs. The truth uses the exact $\sigma(x_*)$ of every query. `00d_validate_heatmap.py` checks the generator (reproducibility, geometry, nesting, shared draws, noise profile), the excess against a near-zero-s.d. truth, and the cell-value formula, before any model runs.

### 3.3 Truth and cell value

**Truth.** Closed form per query, as in T1 (§4.1): $A=\sigma(x_*)/\sqrt\pi$ and $E(q_m)=\int(F_m-\Phi_\tau)^2dt$, the model's own excess.

**Cell value.** For each model, quantity and cell:

$$
\text{value}=\log_2\frac{\text{mean estimate}}{\text{mean truth}},
$$

with means over all toys and queries of the cell. The colour scale saturates at ±3, but each cell prints its unclipped value, so a large error still reads as its size.

- The mean is taken first, the ratio second. A per-query ratio is not used for $\hat E$ because of the scatter of §4.5.
- In the $\sigma=0$ row the true $A$ is 0, so a fixed floor of 0.01 is added to both means for $\hat A$.

Each model uses the estimator of §2.6's legend: $e(q_m)-\hat A$ for the heteroscedastic GP, Dec-ICL and KumoL-Epi, $\hat E_{\text{dir}}$ for TabUD. The value is relative to each model's own truth, so it does not depend on how good the model's forecast is.

### 3.4 Figures and how to read them

**Colour.** Signed: **red** = the estimate is too high, **white** = correct, **blue** = too low; each cell prints its value. Models in the order heteroscedastic GP, Dec-ICL, KumoL-Epi, TabUD. TabUD is labelled "TabUD"; the checkpoint it was run with (its tag) goes in the caption.

**Paper.** One row of four $\hat E$ heatmaps, one per model, with a shared colour scale.

**Appendix.** One row per model, two heatmaps per row ($\hat A$ and $\hat E$).

**Files** (`02_heatmap.py`, in `outputs/figures/heatmap/`): one figure per model (method id) with its $\hat A$ and $\hat E$ panels side by side, `<method id>.png`; the appendix figure with every model, `all_models.png` / `.pdf`; the paper figure, `paper_E.png` / `.pdf`; and in `toy_functions/` one figure per toy (drawn by `00d`): its $f$, the background context and the empty strip in red, with the query positions. The cell values and means go to `outputs/tables/heatmap_<method id>.csv`.

**How to read it.** A model that reads sparse data as noise is red in the left columns of its $\hat A$ panel and blue in the same cells of its $\hat E$ panel. A model that decouples correctly is white in both. The paper shows only the $\hat E$ panels, so its caption points to the appendix for this signature.

**Tilt.** As in T1, the toy functions are closer to the GP's and Dec-ICL's function classes than to TabUD's prior (§2.5). State it.

---

## 4. Ground truth

### 4.1 The quantities

For a query $x_*$ in a task $\tau$ with true conditional law $p_\tau(\cdot\mid x_*)$, a model with forecast $q_m$ reports $\hat A$ and $\hat E$ (§5). On T1 and T2 they are compared with the **realized** truth of that task:

$$
A=e\big(p_\tau(\cdot\mid x_*)\big),\qquad
E(q_m)=\mathbb E_{Y\sim p_\tau}\big[S(q_m,Y)\big]-A=d_S\big(q_m,p_\tau\big).
$$

- $A$ is the score that a forecaster who *knew the task* would still pay: the irreducible floor.
- $E(q_m)$ is the extra score that *this model's own forecast* pays on top of the floor: its excess risk (Hofman et al., 2024).

**Why the model's own excess.** What a user acts on is "how far off is this model's forecast likely to be, beyond the irreducible noise?". Comparing with $E(q_m)$ asks whether a model **knows its own error**. For the baselines, $\hat E=e(q_m)-\hat A$ is the model's self-reported spread beyond its aleatoric part, which equals its true excess only if its members behave like a true posterior over tasks (§2.9, §4.4); the gap between the two is what the tests measure. For TabUD, $\hat E_{\text{dir}}$ is trained to target exactly $E(q_\theta)$ (proposal §3.2). $A$ needs no such choice: it is the same for every model.

**T1, T2 (closed form).** $p_\tau=\mathcal N\big(f(x_*),\sigma(x_*)^2\big)$, so with CRPS (Gneiting & Raftery, 2007)

$$
A=\frac{\sigma(x_*)}{\sqrt\pi},\qquad E(q_m)=\int\big(F_m(t)-\Phi_\tau(t)\big)^2dt,
$$

the Cramér distance on the shared $t$-grid (§4.3), with $\Phi_\tau$ a step at $f(x_*)$ where $\sigma(x_*)=0$ (toy rung 0; $x_*=-5$ on toy rung 3; the $\sigma=0$ row of T2).

### 4.2 Realized loss on real data (T3–T6)

On real data the task law is unknown, and the only ground truth is the observed label $y$ of each test point. Its realized loss is

$$
\ell=\mathrm{CRPS}(q_m,y)=\int\big(F_m(t)-\mathbb 1\{t\ge y\}\big)^2dt,
$$

with the CDF convention of §5.6. Its expectation over $y\sim p_\tau(\cdot\mid x_*)$ is the expected score $A+E(q_m)$, so a single $\ell$ is an unbiased but noisy draw of it. This is why T3 takes a difference of two losses at the same $y$ to cancel $A$, why T4 ranks $\ell$ with total uncertainty, and why T5 and T6 average $\ell$ over test points. None of them compares an estimate with a single realized value (§4.5).

### 4.3 Entropy and excess kernels

$$
e_{\mathrm{CRPS}}(F)=\int F(t)\big(1-F(t)\big)\,dt,\qquad d_S(F,G)=\int\big(F(t)-G(t)\big)^2dt.
$$

```python
def e_crps(cdf, t_grid):
    F = cdf(t_grid)
    return np.trapezoid(F * (1.0 - F), t_grid)

def excess(cdf_model, cdf_true, t_grid):
    d = cdf_model(t_grid) - cdf_true(t_grid)
    return np.trapezoid(d * d, t_grid)

def project(cdfs, weights, t_grid):
    """cdfs: list of callables. Returns (A_hat, e_total, E_hat)."""
    A = sum(w * e_crps(F, t_grid) for w, F in zip(weights, cdfs))
    bar = lambda t: sum(w * F(t) for w, F in zip(weights, cdfs))
    e = e_crps(bar, t_grid)
    assert e - A >= -1e-9, "negative epistemic — projection applied wrongly"
    return A, e, e - A
```

This works for any CDF: Gaussian mixture, binned predictive, point mass, a 999-quantile step function, copula members (§5.5).

**The $t$-grid.** 4096 points spanning $\pm10$ s.d. around the forecast, **widened to also cover the truth**: the true law on T1 and T2, the observed $y$ on T3–T6. One grid construction is shared by every adapter and by `truth.py`. Assert that both CDFs reach their tails inside the grid ($<10^{-4}$ at each end).

**Unit tests.**

- $e_{\mathrm{CRPS}}(\mathcal N(0,\sigma^2))=\sigma/\sqrt\pi$ to $10^{-6}$.
- Agreement with $\tfrac12\mathbb E|Y-Y'|$ by Monte Carlo on a two-component mixture.
- `excess` against the closed-form CRPS of a Gaussian forecast at a point.

**The member-wise rule.** $\hat A$ is the average of member entropies, never a conversion of a pre-aggregated "data uncertainty" scalar. $\mathrm{Var}=\mathbb E[\sigma^2]+\mathrm{Var}[\mu]$ is additive in variance; $\sigma/\sqrt\pi$ is not. A negative $\hat E$ from `project` always means this rule was broken.

### 4.4 What $e_{\text{tot}}-\hat A$ measures

The heteroscedastic GP, Dec-ICL and KumoL-Epi report $\hat E=e_{\text{tot}}-\hat A$ on T1 and T2 (§5.3–§5.5). This is **not** an approximation of the realized divergence $d_S(q_m,p_\tau)$. It is the model's own posterior expectation of that divergence, $\sum_m w_m\,d_S(q_m,F_m)$, and that is an exact identity (derivation in §2.9; it is the decomposition of proposal §2.2). It is non-negative by concavity of $e$, which is what the assertion in `project` checks. It is unbiased for the realized excess only **on average over the tasks consistent with the context**, and only when the members are the exact posterior; when the model is misspecified, the self-predicted excess misses the bias (DEUP's argument; Lahlou et al., 2023, §2). TabUD's $\hat E_{\text{dir}}$ is instead trained on the realized excess itself (proposal §3.2).

**No general ordering between $e(q_m)$ and the realized divergence.** On a single task, either can be much larger:

- *Sharp and wrong.* As the forecast's spread goes to 0, $e(q_m)\to0$ while $d_S$ tends to the size of the error (on toy rung 0, $d_S\to|\delta|$ for a point forecast off by $\delta$). Here $d_S\gg e(q_m)$.
- *Exact.* $q_m=p_\tau$ gives $d_S=0$ and $e(q_m)=A>0$.
- *Centred but over-dispersed.* $q_m=\mathcal N(f,(1.2\sigma)^2)$ against $p_\tau=\mathcal N(f,\sigma^2)$ gives $e(q_m)-A=0.2\sigma/\sqrt\pi\approx0.11\sigma$ but $d_S=\big(\sqrt{2\cdot2.44/\pi}-1/\sqrt\pi-1.2/\sqrt\pi\big)\sigma\approx0.005\sigma$: near the truth the divergence is second order in the spread error, while $e(q_m)-A$ is first order.

An ordering holds only in expectation, for an exact Bayesian: $\mathbb E_{\tau\mid D}[d_S]=e(q)-\mathbb E_{\tau\mid D}[A]\le e(q)$. On average, an exact Bayesian is never more wrong than its own spread suggests; on a single task it can be.

### 4.5 The epistemic scatter and the performance ceiling

**The statement.** No estimator can predict the realized excess of a single task exactly. It can only predict the average excess over the tasks that are consistent with the context.

**Why.** The same context $D$ is compatible with many tasks, and each gives a different true law at the query. Tasks are drawn from a fixed prior, so for any query

$$
\mathbb E\big[E(q_m)\mid D,x_*\big]=\bar E(D,x_*)=\mathbb E_{\tau\mid D}\big[d_S(q_m,p_\tau)\big].
$$

Every estimate is a function of $(D,x_*)$, so $\bar E$ is the best any estimate can do. The realized value equals $\bar E$ plus a zero-mean deviation that the context cannot resolve: the **scatter**. If the deviation were predictable from the context, the forecast itself could be corrected with it.

**How large it is.** The scatter is of the same order as the quantity itself. For a calibrated Gaussian forecast its coefficient of variation is between 0.72 (deterministic task) and 1.41 (noise-dominated task). With a coefficient of variation CV, the best possible error is $\mathrm{CV}^2/(1+\mathrm{CV}^2)$ times the target's second moment, so a perfect estimator has a skill well below 1. On WP2's validation bank, the ceiling of the pooled $\hat E$ skill is bracketed between 0.44 and 0.64 (`training_design.md`, validation section).

**What it means for each test.**

- **T1 (toy set).** The realized excess of one function is jagged; a correct $\hat E$ is a smooth curve through it. A match in level and shape is the expected good result, not a point-by-point match.
- **T2 (heatmap).** Cell values compare means over many toys and queries, where the scatter averages out. This is why the ratio is taken after the mean.
- **T3, T4 (PRR).** The oracle ordering uses each point's realized loss or gain, which no score can know. A perfect score has a PRR well below 1. How far below depends on the dataset and on the forecast's error structure, so PRR values are compared between scores on the same dataset; their mean over datasets is a summary, read together with the per-dataset rows.

**The same point in DEUP.** Lahlou et al. (2023, Fig. 6c and App. D) correlate predicted uncertainty with model residuals and note that the achievable correlation is far below 1. They estimate a best-case upper bound by sampling residuals from each model's own predictive distribution (0.63 ± 0.05 for DEUP against an observed 0.47 ± 0.03) and report the ratio of observed to achievable as their comparison metric. For the same reason, $R^2$ and rank correlation of an estimate against single realized values are not used as grades anywhere in this evaluation.

*Optional reference line for T4.* The same idea applied to PRR: sample $y$ from the model's own forecast and compute the PRR of its score. It shows what PRR the score would get if the forecast were exactly right.

---

## 5. Models and adapters

Every adapter returns a weighted family of predictive CDFs, or a closed form equivalent to one, and the kernel does the rest.

```python
@dataclass
class UQOutput:
    A_hat: np.ndarray       # (n_query,) — y-units
    E_hat: np.ndarray
    e_total: np.ndarray
    cdf: Callable           # the forecast q_m, needed for the truth E(q_m) and the realized loss
    fit_seconds: float
    extras: dict            # native outputs, unprojected, for audit (incl. native variances, §5.4, §5.5)
```

Always fill `extras`: when a figure looks wrong you will want the native numbers without re-running. **Each method runs with its own default preprocessing**; whatever it does internally, its adapter returns quantities in $y$ units.

### 5.1 The models in brief

| Model | What it is | Native output per query | $\hat A$ and $\hat E$ in this evaluation |
|---|---|---|---|
| **Heteroscedastic GP** | A classical Bayesian baseline: two latent GPs, one for the mean $\mu(x)$ and one for the log noise scale $g(x)$, fitted by MCMC on each context (PyMC, "Heteroskedastic Gaussian Processes") | $S=500$ posterior draws of $(\mu(x_*),\sigma(x_*))$ | Member-wise projection of the $S$ Gaussians (§5.3) |
| **Dec-ICL** (Bergna et al., 2026) | TabICL (Qu et al., 2025) fine-tuned (last two transformer layers unfrozen) on a synthetic prior with an explicit latent signal $f$ and Gaussian noise; the generator's $f(x_*)$ and $\sigma^2(x_*)$ supervise two heads | A latent-signal head (a 999-bin distribution over the noiseless $f(x_*)$) and an aleatoric head ($\hat\sigma^2(x_*)$); their convolution is the predictive. Native split: $v_{\text{epi}}$ (variance of the latent head) and $v_{\text{tot}}=v_{\text{epi}}+\hat\sigma^2$ | Member-wise projection of $\mathcal N(c_j,\hat\sigma^2)$ (§5.4) |
| **KumoL-Epi** (Braun et al., 2026) | The marginals of Kumo Tabular-L (Qu et al., 2026b) joined by the copula of EpICL, an epistemic TFM: a head on Kumo Tabular's trunk that emits a warped Student-t process conditioned exactly on the context labels, i.e. a joint law over the queries. KumoL-Epi needs no training of its own: it runs Kumo Tabular-L and EpICL once each | Kumo Tabular-L's 999 quantiles (the marginal $F_t$) and EpICL's copula parameters at the query (noise share $\rho_t$, degrees of freedom $\nu'$). Native split: $\sigma_e^2$ (variance of the regression function under its posterior) and $\sigma_a^2=\sigma_t^2-\sigma_e^2$, with $\sigma_t^2$ Kumo-L's variance | Member-wise projection over its mechanism $\psi=(r',a)$ (§5.5) |
| **TabUD** (ours) | TabICLv2 (Qu et al., 2026a) frozen, with two scalar heads trained on exact replicates from the observed-cut prior (proposal §2.6, §3) | 999 quantiles, $\hat A$, $\hat E_{\text{dir}}$ | The heads, passed through (§5.7) |

**Why KumoL-Epi and not TabICLv2-Epi.** EpICL's copula can be coupled to the marginals of any TFM; Braun et al. (2026) also report TabICLv2-Epi and TabPFN-3-Epi. We use KumoL-Epi for two reasons, both conservative for us:

- EpICL's head was trained on Kumo Tabular's trunk and synthetic prior (Braun et al., 2026, §3). Coupling its copula to TabICLv2's marginals is a transfer the head was not trained for, and could make it underperform on our tests for reasons that are not about the split.
- KumoL-Epi is the strongest published model of this kind: its marginals are Kumo Tabular-L's, the EpICL family holds the five highest Elo scores on joint likelihood in their benchmark, and KumoL-Epi beats Kumo Tabular-L's joint likelihood on 36 of 38 BeyondArena datasets (Braun et al., 2026, §4.1).

Its base forecaster is therefore stronger than TabUD's (Kumo Tabular-L against TabICLv2), which is why T1–T3 grade every model against its own forecast.

### 5.2 Which model runs where

| Model | T1 toy | T2 heatmap | T3 epistemic PRR | T4 forecast PRR | T5 active learning | T6 retrieval |
|---|---|---|---|---|---|---|
| Heteroscedastic GP | ✓ | ✓ (20 toys) | — | — | — | — |
| Dec-ICL | ✓ | ✓ | ✓ | — | — | — |
| KumoL-Epi | ✓ | ✓ | ✓ | — | — | — |
| TabICLv2 | backbone check (§2.7) | — | — | — | — | — |
| TabUD | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

In T4–T6 the total-uncertainty score $e(q_\theta)$ is read from TabUD's own forecast (the frozen TabICLv2 PPD on the heads' forward route), and random, k-center, k-NN, the oracle orderings and the start-only and whole-pool contexts are references, not models.

### 5.3 Heteroscedastic GP (PyMC)

The adapter (`src/adapters/hgp.py`) is working and validated, with a learned constant mean on the log-noise latent (below). It follows the PyMC example "Heteroskedastic Gaussian Processes", section "Sparse Heteroskedastic GP". For reference:

- **Model.** Two latent functions, the mean $\mu(x)$ and the log noise scale $g(x)$, with $y\sim\mathcal N\big(\mu(x),e^{2g(x)}\big)$. $\mu$ has a zero mean function; $g$ has a learned constant mean $m_g\sim\mathcal N(-2,2^2)$ in standardized units (a noise s.d. of about $0.14$ s.d. of $y$ at the prior centre).
- **Approximation.** Each latent is a DTC sparse GP over 40 inducing points evenly spaced on `x_range` (a fixed grid keeps the cost flat in $n$), with whitened inducing values: $u=Lv$, $v\sim\mathcal N(0,I)$, $L=\mathrm{chol}(K_{uu}+10^{-6}I)$, $f(X)=K_{fu}K_{uu}^{-1}u$.
- **Priors.** Generic squared-exponential kernels $\eta^2\,\mathrm{ExpQuad}(\ell)$, deliberately *not* matched to the toy function: $\ell\sim\mathrm{InverseGamma}(\mu_\ell,\sigma_\ell)$ with $(\mu_\ell,\sigma_\ell)$ set from the spread of pairwise context distances (the example's `get_l_prior`); $\eta\sim\mathrm{Gamma}(2,1)$. $y$ is standardized with context statistics before fitting and outputs are mapped back to $y$ units.
- **Inference.** NUTS through numpyro, `target_accept` $=0.95$, 2 chains × (500 tuning + 250 draws), giving $S=500$. Log R-hat, divergences, fit time and the posterior mean of $m_g$ in `extras`; flag fits with R-hat $>1.05$.
- **Prediction.** The example's `conditional`: per posterior draw, mean $K_{su}K_{uu}^{-1}u$ plus a draw from the conditional variance $\mathrm{diag}(K_{ss}-Q_{ss})$. Only marginals at each query enter a member CDF, so the diagonal is exact here.
- **Members.** $\{\mathcal N(\mu_s(x_*),\sigma_s(x_*)^2)\}_{s=1}^S$, $w_s=1/S$, through `project`, so $\hat A=\frac1S\sum_s\sigma_s/\sqrt\pi$.
- **Toy rung 0** (and the $\sigma=0$ row of T2). $\sigma\equiv0$ pushes $g$ towards $-\infty$. Clip $\sigma_s$ at `sigma_floor` and report the clip rate.

**Why the log-noise latent has a constant mean.** With zero mean functions for both latents, the GP reported $\hat A\approx420$ in the sparse strip of toy rung 0 at $n=256$ (and about 100 at $n=1024$), on a deterministic function whose whole range is under 8 units. The σ clip rate was 0 %, so the clip did not cause it: the clip only floors σ from below. The forecast band itself left the plot, so this was what the fitted model reported, and nearly all of it was aleatoric ($\hat E\approx3$ there). Two effects stacked:

1. **A genuine one.** The few gap points deviate from the smooth mean, and raising the noise latent there is cheaper in marginal likelihood than shortening the lengthscale everywhere, so the misfit is read as noise. This is a real property of the heteroscedastic GP, also visible on toy rung 2, and worth showing.
2. **An artifact of the parameterization.** With noiseless data, $g$ must sit far below zero in the dense regions, which a zero-mean GP can only do with a large amplitude. In the data-free gap, $g$ then reverts towards 0 with that large variance, and because $\hat A$ averages $\sigma_s=e^{g_s}$ over draws (a lognormal mean), the upper tail of the draws dominates it.

A learned constant mean lets $g$ sit low without a large amplitude, so data-free regions revert to the task's typical noise level. The first effect stays visible without the second. The mean and its prior are generic choices, independent of the toy function.

### 5.4 Dec-ICL (Bergna et al., 2026)

The decoupled TabICL model, run from its released weights and code. **Check the output format against the released code before finalizing**, and record the code version in `extras`.

**Backbone.** Dec-ICL starts from the public TabICL regression checkpoint (Qu et al., 2025), with the last two transformer layers unfrozen during fine-tuning on the authors' synthetic heteroscedastic prior (Bergna et al., 2026, App. B). TabUD is built on TabICLv2 (Qu et al., 2026a). Any Dec-ICL versus TabUD gap mixes method, backbone and prior, and the thesis says so.

**Native outputs** (Bergna et al., 2026, §3.1, App. C.1):

- a latent-signal head: probabilities $\pi_j$ over fixed target bins $a_0<\dots<a_K$ with centres $c_j$, a distribution over the noiseless $f(x_*)$;
- an aleatoric head: the observation-noise variance $\hat\sigma^2(x_*)$.

The observation-level predictive is their convolution (their Eq. 6).

**Conversion.** Members are the latent values $u$ (under whatever within-bin law their code uses), each with law $\mathcal N(u,\hat\sigma^2)$. Every member shares the same $\hat\sigma$, so

$$
\hat A=\frac{\hat\sigma}{\sqrt\pi}\ \ \text{exactly},\qquad e_{\text{tot}}=e_{\mathrm{CRPS}}(q_m),\qquad \hat E=e_{\text{tot}}-\hat A,
$$

where $q_m$ is **their** observation-level predictive, reproduced exactly as their code builds it (point masses at $c_j$, or mass spread within bins). Any spread *within* a latent bin is uncertainty about $f$, so it belongs to $\hat E$, never to $\hat A$. If their aleatoric head outputs a distribution over $\sigma^2$ rather than a point, use $\hat A=\mathbb E[\sigma]/\sqrt\pi$ over it instead.

**Native ranking scores (T3).** The latent variance $v_{\text{epi}}=\sum_j\pi_jc_j^2-\big(\sum_j\pi_jc_j\big)^2$ and the total $v_{\text{tot}}=v_{\text{epi}}+\hat\sigma^2$ (Bergna et al., 2026, App. C.1). These are the scores their active-learning experiments rank with (their §5.3 and App. G.2).

**Checks and logs.**

- Unit test: our $q_m$, integrated over their observation bins, reproduces their observation-level bin masses to $10^{-6}$.
- On toy rung 0, $\hat\sigma\to0$: clip at `sigma_floor` and report the clip rate. The latent bin width puts a floor under $e_{\text{tot}}$, so log the bin width in $y$ units.
- Log $\pi$, $\hat\sigma$, $v_{\text{epi}}$ and $v_{\text{tot}}$ in `extras`.

### 5.5 KumoL-Epi (Braun et al., 2026)

Run from the released EpICL code and weights (`https://github.com/ElSacho/EpICL`) with **one estimator**, KumoL-Epi (1), the configuration Braun et al. use for active learning and out-of-distribution detection (their App. I.1.3, I.6). Record the code version in `extras`.

**What it is.** EpICL is a head trained on the trunk of Kumo Tabular (Qu et al., 2026b), frozen except its last two in-context layers. At every query and at copies of the context inputs, the head emits a mean, a noise variance, an amplitude and kernel features; together they define a process that is conditioned **exactly** on the context labels as a warped Student-t process (Braun et al., 2026, §2.1), so EpICL outputs a joint law over the queries rather than marginals only. Copula coupling then keeps EpICL's copula and swaps its marginals for those of another TFM (their §2.3). KumoL-Epi has the marginals of Kumo Tabular-L and the copula of EpICL; it keeps Kumo Tabular-L's total variance and splits it with EpICL's weights (their App. A.6).

**Native outputs per query.** Kumo Tabular-L's 999 quantiles, which define the marginal CDF $F_t$; EpICL's noise share $\rho_t=\sigma^2(x_t)/[\Sigma_T]_{tt}$ and the copula's degrees of freedom $\nu'$; and the native split $\sigma_e^2$, $\sigma_a^2$, computed in their code by Gauss–Hermite quadrature and rescaled so that $\sigma_e^2+\sigma_a^2$ is Kumo-L's exact variance $\sigma_t^2$ (their §2.4, App. A.6).

**Its members.** In their construction (App. A.6, proof of Prop. A.6), a label is

$$
y_t=F_t^{-1}\big(T_{\nu'}(s_t)\big),\qquad s_t=\sqrt{r'}\big(\sqrt{1-\rho_t}\,a+\sqrt{\rho_t}\,e\big),\qquad r'=\nu'/\chi^2_{\nu'},\ \ a,e\sim\mathcal N(0,1),
$$

with $T_{\nu'}$ the Student-t CDF. The mechanism is $\psi=(r',a)$: given $\psi$, the noise $e$ is drawn afresh for each label, and two replicates share $\psi$, which is how they define the split (Prop. A.7). Given $\psi$, the member CDF is closed form:

$$
F_\psi(y)=\Phi\!\left(\frac{T_{\nu'}^{-1}\big(F_t(y)\big)/\sqrt{r'}-\sqrt{1-\rho_t}\,a}{\sqrt{\rho_t}}\right),
$$

and the members mix back exactly to $F_t$, since $s_t\sim t_{\nu'}$.

**Conversion.**

$$
\hat A=\sum_\psi w_\psi\,e_{\mathrm{CRPS}}(F_\psi),\qquad e_{\text{tot}}=e_{\mathrm{CRPS}}(F_t),\qquad \hat E=e_{\text{tot}}-\hat A,
$$

with the expectation over $a$ by Gauss–Hermite quadrature (20 nodes) and over $r'$ at the midpoint quantiles of its law (8 nodes), the node counts their code uses for the copula. $F_t$ is piecewise-linear through Kumo-L's 999 quantiles, the convention of §5.6, used for every quantile model here; this is the one place our convention differs from theirs (exponential tails; their §4.1).

**Native ranking scores (T3).** $\sigma_e^2$ and $\sigma_t^2=\sigma_e^2+\sigma_a^2$, as their code returns them. EpICL ranks with these: $\sigma_e$ in its out-of-distribution test, and the epistemic variance in its active-learning rules (their §4.2.1, App. I.6).

**Checks and logs** (`00c`).

- With a Gaussian copula ($\nu'=\infty$, so $r'=1$) and $\rho_t=1$, every member equals $F_t$: $\hat E=0$ and $\hat A=e_{\text{tot}}$.
- With $\rho_t\to0$, every member is a point mass: $\hat A\to0$.
- The quadrature mixture $\sum_\psi w_\psi F_\psi$ reproduces $F_t$ on the $t$-grid to $10^{-4}$.
- Log the quantiles, $\rho_t$, $\nu'$, $\sigma_e^2$, $\sigma_a^2$ and $\sigma_t^2$ in `extras`.

**Cost.** Exact conditioning costs $O(n^3)$ time and $O(n^2)$ memory in float64; Braun et al. run it exactly up to 19K context rows (their §3), above every context of this protocol (at most 16K rows, §6).

### 5.6 TabICLv2 (Qu et al., 2026a)

Total only. `e_total` and `cdf` come from the 999 raw quantiles at levels $k/1000$: the CDF is piecewise-linear through them, 0 below the first and 1 above the last, and its entropy is integrated exactly segment by segment. `A_hat` and `E_hat` are `None`; the evaluator skips them rather than coercing them to zero. Used only in the backbone check (§2.7).

### 5.7 TabUD

$\hat A$ from the aleatoric head and $\hat E=\hat E_{\text{dir}}$ from the epistemic head (proposal §3.2); `e_total` and `cdf` from the quantile head. Also log $e(q_\theta)-\hat A$ in `extras`, which is the amortization gap of proposal §3.5.

**Implementation** (`src/adapters/tabud.py`). The model is `tabud.inference.TabUDRegressor` (experiment1): `fit` on the context, `predict_uncertainty` on the queries, which returns the 999 raw quantiles, $\hat A$, $\hat E_{\text{dir}}$ and $e(q_\theta)$ in $y$ units.
- **Forward route.** WP2's raw training-mode forward of the frozen TabICLv2 (`training_design.md`, Architecture, "Forward route"), the route the heads were trained on, not `TabICLRegressor`. X and y are scaled as the training prior scaled them, with constants from the context only (robust clamp at mean ± 4 std, then standardization); quantiles map back affinely, and $\hat A$, $\hat E$, $e(q_\theta)$ scale with the context's y std.
- **Conversion.** $\hat A$ and $\hat E$ are passed through unchanged: the heads predict them, so there is no member family to project. $q_m$ is the CDF piecewise-linear through the 999 quantiles, the convention of §5.6, and `e_total` is its exact entropy.
- **`e_total` is computed, never assembled.** It is $e(q_m)=\int F_m(1-F_m)$ of the forecast itself, integrated exactly from its quantiles, never $\hat A+\hat E$. The two heads are trained separately and nothing ties their sum to $e(q_m)$, so in the figures $\hat A$ tracking $e(q_m)$ wherever the context is dense, and falling below it only where epistemic uncertainty rises, is a learned behaviour of the aleatoric head, not a construction. For the same reason $e(q_m)-\hat A$ is close to $\hat E$ but not identical to it: $\hat A+\hat E$ estimates the forecast's expected score $A+E(q_m)$, which equals $e(q_m)$ only when $q_m$ is the exact Bayes predictive (the CRPS divergence is symmetric). This is what T4 tests on real data. $e(q_m)-\hat A$ itself is logged in `extras` as the amortization gap (proposal §3.5) and is not drawn. `extras` holds the quantiles, both heads' outputs, $e(q_\theta)$, the amortization gap, the y scale and the checkpoints. Unit test: `00c` (conversion only).
- **Native ranking scores (T3).** $\hat E_{\text{dir}}$ and $e(q_\theta)$: TabUD's split is natively in CRPS units, so its row is the same in the main table and in the appendix check.
- **Which checkpoints** (`01_toy.py --checkpoint`). Each choice is its own method id, `tabud_<tag>`, with its own outputs and figures:
  - `bestA` / `bestB`: that arm's best checkpoints on WP2's validation bank so far, by **unweighted** pooled validation MSE, i.e. the $p=0$ cell (`tabud.inference.best_by_validation`, the rule of `training_protocol.md` §9.2 step 1, searched in every run of the current round under `/private/groups/ioannidislab/UQ_decoupling_exp_new/runs`). For A per head, so $\hat A$ and $\hat E_{\text{dir}}$ may come from different head pairs; for B one configuration as a whole (fork + both heads). `bestA_p1` / `bestB_p1` select in the $p=1$ cell (weighted MSE). The prior and seed of the cell are set in `configs/methods.yaml` (carved, seed 0).
  - Explicit checkpoint files of either arm, with `--tag` naming them: two A best files (`_A.pt`, `_E.pt`), one B best file, or a stage file with `--pair`. This is how the candidates of the selection below are run. Only files under the WP2 runs folder are accepted.
  - Best files are overwritten while a run trains, so the outputs record the exact files loaded (path and modification time), and saved outputs made with other checkpoints are never reused silently: the run stops and asks for `--overwrite`.
- **Which model is run where.** WP2 selects learning rates on its validation bank. The final model (arm and loss exponent $p$) is chosen among the four candidates (arms A and B, $p=0$ and $p=1$) by **T3**: the candidate with the highest PRR of $\hat E_{\text{dir}}$, averaged over the datasets of §6 (each dataset's mean over seeds), is the final model (`training_design.md`, sweep and selection). The final model is then run on every test. The ablation counterparts of the final model (the other $p$, the other arm, the i.i.d. prior) run on T2–T5.
- **Not the same forecast as the TabICLv2 row.** The TabICLv2 adapter (§5.6, backbone check) runs `TabICLRegressor` with its preprocessing and ensemble, so its $q_m$ differs from TabUD's. Compare their forecasts only through this route.

---

## 6. Real data: datasets and splits (T3–T6)

T3–T6 use the regression tasks of BeyondArena (Purucker et al., 2026), with the dataset selections and split rules of EpICL's batch active-learning experiments (Braun et al., 2026, §4.2.1, App. H, Table H.1, App. I.2), which follow the pool-based protocol of Holzmüller et al. (2023) with real labels. Datasets with more than 20K rows are cut to a fixed random subset of 20K rows, the same for every method. Inputs are prepared as in EpICL's code; the TFMs see the raw columns, and the one non-TFM rule (k-center, T5) sees a PCA to 100 components on datasets with more than 100 features (their App. I.1.3).

| Set | Datasets | Used by | Per (dataset, seed) | Seeds |
|---|---|---|---|---|
| **Small** | The 31 datasets of EpICL's small budget (BeyondArena datasets with at least 620 rows) | T5 small budget | 20 initial labels, a pool of 300 rows, 300 test rows | 5 |
| **Large** | The 16 datasets of EpICL's large budget (those of the 31 with at least 10K rows; 3 have more than 100 features) | T3, T4, T5 large budget, T6 | A test set of 20 % of the rows; the other 80 % are the **full context** (T3, T4) and hold the 256 **initial rows** (T3's small context, T5's initial labels, T6's starting context); for T5 the rest of the 80 % is the pool; for T6 a 1,000-row pool is drawn from the rest of the 80 %, and 200 test queries from the test set | 5 |

- **One split per (dataset, seed)** on the large set, shared by T3, T4, T5 and T6, so that the 256 initial rows are the same set wherever they appear. The full context holds up to 16K rows.
- **Stored.** Splits, initial rows, pools and query draws are fixed once and stored in `outputs/raw/`, as both reference papers do (Bergna et al., 2026, App. G.5; Braun et al., 2026, App. I.2). If EpICL's released code exposes its splits and seeds, they are reused; otherwise they are drawn with the rules above (TBD, §14).
- **Test points are never context rows**, in any of the four tests.

> **TBD — dataset list.** The exact 31 and 16 dataset names and BeyondArena task ids, copied from Braun et al. (2026, Table H.1) and their code.

---

## 7. T3 — Epistemic-ranking PRR

### 7.1 What it shows

Whether a model's epistemic estimate tells which of its predictions would improve with more data. This is what "epistemic" means operationally, and it gives an epistemic ground truth on real data without replicates. It is the comparison of the split on real data across all three models, and it selects TabUD's final model (§5.7).

**The idea.** Each model predicts every test point twice, with a small context and with the full one, and its improvement is ranked:

$$
\Delta_i=\mathrm{CRPS}\big(q_i^{\text{small}},y_i\big)-\mathrm{CRPS}\big(q_i^{\text{full}},y_i\big).
$$

In expectation, $\Delta_i$ is the excess with the small context minus the excess with the full one. The aleatoric term is the same in both and cancels. So $\Delta$ measures reducible error only. Each model's $\Delta_i$ comes from its **own** two forecasts, and its oracle orders its own $\Delta_i$.

### 7.2 Construction

1. **Data.** The large set of §6: 16 datasets, 5 seeds.
2. **Contexts.** Small = the 256 initial rows. Full = the full context (the 80 % of rows outside the test set).
3. **Scores.** From the small-context forward only; nothing from the full-context forward is used for ranking. Each model has an epistemic score and its total:

| Model | Main table (native) | Appendix check (CRPS projection) |
|---|---|---|
| Dec-ICL | $v_{\text{epi}}$ against $v_{\text{tot}}$ (§5.4) | $e(q_m)-\hat A$ against $e(q_m)$ |
| KumoL-Epi | $\sigma_e^2$ against $\sigma_t^2$ (§5.5) | $e(q_m)-\hat A$ against $e(q_m)$ |
| TabUD | $\hat E_{\text{dir}}$ against $e(q_\theta)$ (§5.7) | same |

The main table uses each model's native scores because those are what the models were built and evaluated with (Bergna et al., 2026, §5.3; Braun et al., 2026, §4.2.1, App. I.6); our CRPS projection is the check that the conclusion does not depend on the units. Only the ordering matters here, so a variance and its standard deviation give the same PRR.

4. **Rejection curve.** Sort the test points by a score, highest first. After rejecting the first $k$, the curve value is the summed $\Delta$ of the retained points divided by the total count $N$; rejected points contribute 0.
5. **Reference curves.** Random rejection is the straight line from the mean $\Delta$ to 0. The oracle ordering sorts by $\Delta_i$ itself.
6. **PRR.**

$$
\mathrm{PRR}=\frac{AU_{\text{random}}-AU_{\text{score}}}{AU_{\text{random}}-AU_{\text{oracle}}},
$$

with $AU$ the area under each curve. 1 is the oracle ordering, 0 is random, negative is worse than random.

### 7.3 Outputs

- **Main table.** Rows: the 16 datasets, plus a last row with the mean over datasets (95 % Student interval over datasets). Columns: Dec-ICL, KumoL-Epi, TabUD, each with two sub-columns, the epistemic score and the total. Cells: absolute PRR, mean ± s.d. over seeds. It shows which model's epistemic estimate ranks reducible error best, and, within each model, what the split adds over its own total.
- **Appendix table.** The same layout with the CRPS projection for Dec-ICL and KumoL-Epi.
- **Paper figure.** One illustrative dataset, TabUD's rejection curves: oracle, $\hat E_{\text{dir}}$, $e(q_\theta)$, random, averaged over seeds. It shows the reader what PRR measures.
- **Appendix figure.** One panel per (dataset, model) with the same four curves.

### 7.4 Reading notes

- $\Delta_i$ can be negative for single points, so a curve can dip below 0 before returning to it. The PRR formula is unchanged.
- $\Delta_i$ is a difference of two noisy losses, so absolute PRR values will be low (§4.5).
- **Comparing models.** Each model ranks its own $\Delta_i$ against its own oracle, so a stronger forecaster does not win by default. The reachable PRR still depends on the forecast's error structure (how much of its loss more data removes), which differs between Kumo Tabular-L, TabICL and TabICLv2 forecasts, and the direction of that effect is not fixed. The within-model gap, epistemic score against total, is read alongside the absolute values for that reason.
- **The 256-row contrast** is a choice, and the result may depend on it (§14).

---

## 8. T4 — Forecast-error-ranking PRR

### 8.1 What it shows

Whether TabUD's two heads together predict how large the forecast's loss will be, better than the forecast's own spread does. The decomposition comes from the expected score (proposal §2.2), so this is the test of the heads' sum.

- $e(q_\theta)$ is what the forecast expects to pay if it is right about itself.
- $\hat A+\hat E_{\text{dir}}$ is the learned estimate of what it actually pays (the expected score of $q_\theta$; proposal §2.2, §5.7 above).
- Both score the same forecast and the same errors, so the comparison is clean.

The observed loss on real data includes noise (§4.2), so total uncertainty is the right ranker of it. That is why the sum is used here.

**Why TabUD only.** For every model whose split is a member-wise projection (the heteroscedastic GP, Dec-ICL, KumoL-Epi), $\hat A+\hat E=e(q_m)$ by construction (§4.3), so it has one ranker, not two.

### 8.2 Construction

1. **Data.** The large set of §6: 16 datasets, 5 seeds.
2. **Forecast.** Context = the full context; queries = the test set. One raw forward of TabUD, the route the heads were trained on (§5.7).
3. **Loss.** $\ell_i=\mathrm{CRPS}(q_i,y_i)$ per test point, with the CDF convention used everywhere else (§4.2, §5.6).
4. **Scores.** $s_i^{\text{tot}}=e(q_i)$ and $s_i^{\text{dec}}=\hat A_i+\hat E_i$.
5. **Rejection curve, references and PRR** as in T3 (§7.2), with $\Delta_i$ replaced by $\ell_i$. Rejected points are handed to an oracle that knows the outcome; a point mass at the true $y$ has a CRPS of exactly 0.

### 8.3 Outputs

- **Table.** Rows: the 16 datasets, plus the mean over datasets. Columns: the PRR of $\hat A+\hat E$ and of $e(q)$ (mean ± s.d. over seeds). The caption gives their paired difference, mean over datasets with a 95 % Student interval.
- **Appendix figure.** One panel per dataset with four curves (oracle, $\hat A+\hat E$, $e(q)$, random), averaged over seeds.

**Expectation, stated before running.** The two scores differ only where the backbone is wrong about itself, so the gap on ordinary splits may be small. A perfect score has a PRR well below 1 (§4.5); the optional reference line of §4.5 shows what PRR the score would reach if the forecast were exactly right.

---

## 9. T5 — Active learning

### 9.1 What it shows

Whether picking the pool points TabUD is most epistemically uncertain about makes its forecast improve faster than the alternatives. It checks whether $\hat E_{\text{dir}}$ **selects useful data**, not whether it is numerically right. It is a matched comparison inside TabUD (the outline above T1): every rule's labels are scored by the same forecast, so only the acquisition differs, as in Braun et al. (2026, App. I.2).

The protocol is the pool-based protocol of Holzmüller et al. (2023), with real labels, at the two budgets of Braun et al. (2026, §4.2.1, App. I.1.3, I.2). Unlike their best rule (integrated variance reduction, Cohn et al., 1996), which needs a joint covariance over the pool and the test inputs, every rule here scores pool points one by one; TabUD outputs marginals only. This is uncertainty sampling, the rule of Bergna et al. (2026, §5.3, App. G.2).

### 9.2 Protocol

| Budget | Data (§6) | Start | Acquisition | End | Pool | Test |
|---|---|---|---|---|---|---|
| **Small** | 31 datasets, 5 seeds | 20 labels | **One point at a time**, 100 steps | 120 labels | 300 rows | 300 rows |
| **Large** | 16 datasets, 5 seeds | 256 labels (the initial rows) | Batches of **64**, 64 batches | 4,352 labels | the rest of the 80 % | the 20 % test set |

- **Loop.** At each step the predictor, with the current labelled set as context, scores every remaining pool point; the rule picks the next point (small budget) or the next 64 points (large budget); they are labelled and added. No training.
- **Predictor.** TabUD's forecast, the frozen TabICLv2 PPD on the heads' forward route (§5.7), refitted in context after every step. The same forecast scores every rule's labels, and its own forward gives the $e(q)$, $\hat E$ and $\hat A$ scores.
- **Out of training range.** The small budget starts at 20 rows, below the 64 rows TabUD's heads are trained on and below the roughly 307 rows TabICLv2 was pretrained on. It is kept to match Braun et al. (2026), and stated with the results.

### 9.3 Rules

| Rule | Picks |
|---|---|
| Random | Uniformly from the pool |
| k-center | Greedy farthest-first traversal in input space (Sener & Savarese, 2018), as in Braun et al. (2026, App. I.1.3): each pick is the pool row farthest, in Euclidean distance on standardized inputs (a PCA to 100 components above 100 features), from the labelled rows and the rows already picked. It uses no model, no labels and no test inputs: it fills the largest empty region of input space first |
| $e(q)$ | The largest total spread $e(q_\theta)$ |
| $\hat E$ | The largest $\hat E_{\text{dir}}$ |
| $\hat A$ (negative control) | The largest $\hat A$. It chases noise, so it should be the worst rule, which shows that the split points the right way |

At the large budget, a score rule takes the 64 highest-scoring pool rows of the step, and k-center makes 64 farthest-first picks.

- **Matched comparison.** $\hat E$ against $e(q)$, on the same forecast, is the claim. k-center is the distance-only control: if $\hat E$ only matches k-center, the head is acting as a distance-to-data detector.
- **The $\hat A$ rule** is always run and saved; tables and figures include it only with `--include-ahat`.

### 9.4 Metrics and reporting

**Metrics.** On the test set after every step: CRPS and RMSE (§4.2, §5.6).

**Reporting**, one set per budget:

1. **Learning curves** (main text): mean log CRPS and mean log RMSE on the test set against the number of labels, the log averaged over seeds and then over datasets (Braun et al., 2026, Fig. 4). Points every 10 labels at the small budget and every 256 labels at the large one.
2. **Error relative to random** (main text or appendix): the ratio of each rule's error to random's, minus 1, from the log averaged over seeds and then over datasets, along the budget (Braun et al., 2026, Fig. I.1); and a summary table of that ratio averaged along the budget, mean over datasets with a 95 % Student interval and the number of datasets where the rule beats random (their Tables I.1–I.2).
3. **Final-step table** (appendix): per rule, metric and dataset, the value after the last step, mean ± s.d. over seeds (Bergna et al., 2026, Table 2).

**Expectation, stated before running.** Uncertainty sampling is a weak rule in both reference papers: in Braun et al. (2026, Table I.1) the marginal rules cut 2.5–5.4 % of random's error at the small budget, against 11 % for integrated variance reduction, and at the large budget taking the top points of a marginal score does not beat random (their §4.2.1); in Bergna et al. (2026, Table 8) epistemic sampling loses to random on two of five datasets. The claim to make is $\hat E$ against $e(q)$, not a large margin over random.

---

## 10. T6 — Context retrieval

### 10.1 What it shows

For one query and a fixed starting context: given an extra labelled pool and a budget of $N$ rows, which selection rule gives the best forecast at that query? It compares greedy selection by the reduction of $\hat E_{\text{dir}}$ at the query with the common k-NN retrieval (Thomas et al., 2024; Ma et al., 2024) and with random selection. It is the proof of concept of epistemic-guided context retrieval (proposal §4.9), run on a TabUD checkpoint with no extra training.

### 10.2 Set-up

| Element | Setting |
|---|---|
| Data | The large set of §6: 16 datasets, 5 seeds |
| Starting context $S_0$ | The 256 initial rows |
| Pool | 1,000 rows, labels known |
| Queries | 200 points of the test set |
| Budgets $N$ | 16, 64, 256 (so contexts of 272, 320 and 512 rows) |

### 10.3 Methods

| Method | Rule | Where reported |
|---|---|---|
| Start only | $S_0$, no additions (reference) | Appendix (per dataset) |
| Random | $N$ random pool rows, the same for all queries | Both tables |
| k-NN | The $N$ pool rows nearest to $x_*$ in standardized $X$ | Reference of the main table; appendix |
| $\hat E$-greedy | Below | Both tables |
| $e(q)$-greedy | The same procedure with $e(q_\theta)$ as the score: the control that tells whether a gain comes from the epistemic head or from the greedy search | Both tables |
| Whole pool | $S_0$ + all 1,000 pool rows (reference) | Appendix (per dataset) |

**$\hat E$-greedy.** Selection runs in 8 rounds, adding $b=N/8$ rows per round. In each round, for each query:

1. Build a shortlist of 64 candidates from the remaining pool: the 32 nearest to $x_*$ and 32 drawn uniformly at random.
2. For each candidate $c$, run the model with context $S\cup\{c\}$ and read $\hat E_{\text{dir}}(x_*,S\cup\{c\})$.
3. Add the $b$ candidates with the lowest value to $S$.

This costs 512 small forwards per query at any budget.

**Why a mixed shortlist.** Scoring the whole pool every round costs 1,000 forwards per round. A shortlist of nearest neighbours only would let $\hat E$ do no more than reorder k-NN's own picks, which contradicts the reason for the test: informative rows may be spread out, not near (proposal §4.9). A purely random shortlist would almost never contain the nearest rows and would handicap $\hat E$ against k-NN, which sees the whole pool. The mixed shortlist lets $\hat E$ take k-NN's picks when they are best and go elsewhere when they are not.

**Fallback: a shortlist that grows with the budget.** At $N=256$, $b=32$, half the shortlist: if the head cannot separate candidates well, $\hat E$-greedy can end up taking the 32 nearest rows every round and reproducing k-NN. If, at $N=256$, the share of picks from the random half (§10.4) is near zero and $\hat E$-greedy is within noise of k-NN, rerun both greedy methods with a shortlist of $\max(64,8b)$ candidates per round, half nearest and half random (256 at $N=256$, so 2,048 forwards per query). `06_retrieval.py --shortlist dynamic`.

### 10.4 Metric and reporting

**Metric.** Per (dataset, seed, method, budget): the mean realized CRPS over the 200 queries (§4.2), and the RMSE over them. Never $\hat E$ itself.

**Main table.** Rows: $N=16,64,256$. Columns: Random, $e(q)$-greedy, $\hat E$-greedy, each with CRPS and RMSE sub-columns. Cells: the error relative to k-NN,

$$
100\cdot\Big(\frac{\text{metric}}{\text{metric of k-NN}}-1\Big)\ \%,
$$

computed per (dataset, seed), averaged over seeds and then over datasets, with a 95 % Student interval over datasets and the number of datasets where the method beats k-NN. The ratio removes the different scales of the datasets; k-NN is the reference, so it has no column (it would be 0).

**Appendix table.** Per dataset, the absolute CRPS and RMSE of every method (start only, random, k-NN, $e(q)$-greedy, $\hat E$-greedy, whole pool) at every budget, mean ± s.d. over seeds.

**Reported alongside.**

- The share of selected rows that came from the random half of the shortlist. Near zero means $\hat E$ behaves like k-NN, which is a finding in itself, and it decides the fallback (§10.3).
- Exhaustive scoring of the whole pool for 20 queries, to show what the shortlist loses.

**Check before building** (`06_retrieval.py --resolution-check`). Adding one row to 256 may move $\hat E$ by less than the head can resolve. For a few queries, look at the spread of $\hat E(x_*,S\cup\{c\})$ over candidates. If it is flat, score blocks of 8 rows instead of single rows.

**Cautions, stated with the results.**

- **Selection sees the labels.** The heads' targets are valid because every training split rule looks at $X$ only. Greedy selection uses each candidate's label through the forward pass, so $\hat E$ can be biased low on the chosen context. This is why the metric is the realized loss.
- **The whole-pool line may win.** TabICLv2 takes tens of thousands of context rows, so a small budget is artificial at these dataset sizes.
- **Use a checkpoint trained with subsampled contexts.** WP2's stage-1 subsampled pass (`training_design.md`, task construction) shows the heads the same task under two contexts; it is what teaches the head how $\hat E$ changes with the context.

---

## 11. RNG streams

Every RNG stream hangs off `base_seed`:

- **T1:** function `toy_seed` (frozen by curation); context of toy rungs 0, 1, 2 `[base, toy, 1]`, shared across them; noise $\varepsilon$ `[base, toy, 2]`, shared across all four rungs by index; model fit `[base, toy, rung, 3, n]`; context of toy rung 3 `[base, toy, 4]`.
- **T2:** `[base, 2, toy, k]` with $k=0$ the function $\theta$, 1 the strip position, 2 the background ($n_{\text{bg}}$, $\sigma_{\text{bg}}$, context $x$, in that order), 3 the nested strip draw, 4 the background noise $\varepsilon$, 5 the strip noise $\varepsilon$, all shared by the toy's 25 cells; model fit `[base, 2, toy, 6, i_n, i_s]` per cell.
- **T3–T6:** splits, initial rows, pools and query draws as stored in `outputs/raw/` (§6). T5's random rule and T6's random method and shortlist halves get their own streams per (dataset, seed); layout TBD when `active_learning.py` and `retrieval.py` are written.

One parquet per (test, method, configuration, $n$ or cell, seed) in `outputs/raw/`, reused on re-runs; figures go to `outputs/figures/`, tables to `outputs/tables/`.

---

## 12. Gotchas

1. **The truth code is a model too.** Validate it before running any model. `00b_validate_estimators.py`:
   - **$A$:** on toy rungs 0–3, at 50 queries with $10^5$ replicate pairs, $\tfrac12|y^{(1)}-y^{(2)}|$ averaged per query must lie within 3 Monte Carlo standard errors of $\sigma(x_*)/\sqrt\pi$. This shows exactly 0 on toy rung 0, a flat line on toy rung 1, the noise bump on toy rung 2 and the ramp on toy rung 3.
   - **$E$:** for a fixed, deliberately wrong Gaussian forecast, the average over $R=100$ replicates of $\mathrm{CRPS}(q_m,y^{(r)})$ minus the unbiased replicate entropy $\frac{1}{R(R-1)}\sum_{r<s}|y^{(r)}-y^{(s)}|$, repeated 1000 times, must average to the closed-form $\int(F_m-\Phi_\tau)^2dt$ within 3 standard errors. This checks the closed-form excess (T1, T2) and the CRPS at an observation (§4.2, T3–T6) against each other; it also reports the per-query s.d. at $R=100$.

   The replicate formulas are the estimators of the training targets (WP1; proposal §2.4–§2.5); auditing them here, once, lets the training documents cite this check instead of repeating it.
2. **Test the conversion, not the model.** `00c_validate_adapters.py` unit-tests each adapter's path from native outputs to `UQOutput` with synthetic native outputs and closed-form answers, no model fit:
   - $M$ identical members $\mathcal N(\mu,s^2)$ must give $\hat A=e_{\text{tot}}=s/\sqrt\pi$ and $\hat E=0$;
   - a Gaussian mixture must match the folded-normal closed form;
   - Dec-ICL: a one-hot latent distribution must give $\hat E\approx0$ (up to the bin-width floor) and $\hat A=\hat\sigma/\sqrt\pi$; our $q_m$ must reproduce their observation-level bin masses;
   - KumoL-Epi: the three checks of §5.5;
   - TabUD: quantiles and heads pass through unchanged, and `e_total` is the quantile CDF's own entropy, never $\hat A+\hat E$;
   - use several query rows with distinct parameters, so that an axis mix-up fails.

   Tolerances: $10^{-6}$ relative on $\hat A$ and $e_{\text{tot}}$; $10^{-6}$ of $e_{\text{tot}}$ absolute on $\hat E$ (quadrature tolerance of §5.5 for KumoL-Epi).
3. **$\sigma\to0$.** Log-parameterized heads diverge on toy rung 0, at the left edge of toy rung 3 and in the $\sigma=0$ row of T2. Clip every predicted σ at `sigma_floor` and **report the clip rate**: a method that passes toy rung 0 only because of the clip has not passed it.
4. **No tuning on query points.** Baselines may use a validation split carved from the context, never the queries. On T3–T6, test points never enter the context (§6).
5. **Fix the row set, the toy function and the T2 grid before the first run.** Adding methods after seeing results, re-curating $f$ after seeing figures, or re-tuning the heatmap grid after seeing cells is how benchmarks become advocacy. The two recorded deviations are `n_grid` and toy rung 3 (§1).
6. **Mean first, ratio second.** A single realized excess or loss carries the scatter of §4.5. T2 takes the ratio of means; T3 and T4 rank realized losses; T5 and T6 average realized losses over test points. Never grade $\hat E$ against one realized value, and never report $R^2$ or rank correlation against realized truth as a grade.

---

## 13. Order of work

| # | Task | Size |
|---|---|---|
| 1 | `entropy.py` and its unit tests; `truth.py` + `00b` estimator checks (toy rungs 0–3) | half a day |
| 2 | Toy function + curation script + toy rung configs, including toy rung 3 and its context draw | half a day |
| 3 | Heteroscedastic GP adapter; run it on toy rungs 0–3 | half a day |
| 4 | `figures.py`: three-row context figures, 2×4 paper figure | half a day |
| 5 | TabICLv2 adapter + backbone check (§2.7). **Decision point:** keep $f$ or re-choose the seed (§2.2) | half a day |
| 6 | TabUD adapter + `00c`; toy set at `n_grid` $=\{64,256,1024,4096\}$ (nested-context assert, §1) | TBD |
| 7 | Dec-ICL adapter from the released code + `00c`; run on T1 | 1 day |
| 8 | KumoL-Epi adapter from the released EpICL code (members, quadrature, native split) + `00c`; run on T1 | 1 day |
| 9 | T2: probe-strip generator + `00d` gate, cells, heatmap figures; all four models on 20 toys | 1 day |
| 10 | BeyondArena datasets and stored splits (§6) | 1 day |
| 11 | T3 (all three models; selects TabUD's final model) and T4 (TabUD): PRR scripts on the stored splits | TBD |
| 12 | T5 harness: both budgets, five rules, metrics, curves and tables | 1.5 days |
| 13 | T6: retrieval script, starting with the resolution check (§10.4) | TBD |

Items 1–5 already give a reportable result: the toy figures for the heteroscedastic GP, plus the motivating TabICLv2 figure. The baselines (heteroscedastic GP, Dec-ICL, KumoL-Epi) are run on T1–T3 once items 7–11 are written. After WP2's learning-rate selection, the four TabUD candidates run on T3, the winner on every test, and its ablation counterparts on T2–T5 (§5.7).

---

## 14. Open items

1. Dataset list and splits of §6: the exact 31 and 16 BeyondArena datasets, and whether EpICL's released code exposes its splits and seeds.
2. Dec-ICL's and KumoL-Epi's output formats in their released code (§5.4, §5.5), including how KumoL-Epi exposes $\rho_t$ and $\nu'$.
3. Kill criterion for the evaluation.
4. **Model selection on the test data.** The final TabUD model and its $p$ are chosen with T3 (§5.7), and T3 is then reported. That is mildly optimistic for TabUD's row. Either state it with the results, or select on a fixed subset of datasets and report on the rest. TBD.
5. **T4 may show a small gap.** $\hat A+\hat E$ and $e(q)$ differ only where the backbone is miscalibrated; on ordinary splits the difference could be within noise (§8.3).
6. **T3 and T6 depend on how sensitive $\hat E$ is to the context.** Both are constructions with no published reference numbers. The T3 contrast of 256 rows against the full context is one choice, and the result may depend on it. The resolution check (§10.4) is the first look at this sensitivity, and the share of picks from the random half decides T6's fallback (§10.3).
7. **No ground-truth test beyond 1-D.** The only "is the number right" evidence in this evaluation is 1-D with Gaussian noise (T1, T2); what the observed cut gives up (latent confounding, proposal §2.6) is not measured here. A reliability plot from WP2's validation bank costs nothing and could sit in the appendix.
8. **A target-aware rule for T5** (optional). An analogue of integrated variance reduction for TabUD: pick the pool point whose fantasized label (the forecast median, or $\mu\pm\sigma$ as in Braun et al.'s autoregressive baseline, App. I.1.3) most lowers the summed $\hat E_{\text{dir}}$ over a subsample of test inputs. Not in the protocol; only if time allows.

---

## References

- Bergna, R., Depeweg, S., & Hernández-Lobato, J. M. (2026). Decoupled PFNs: Identifiable epistemic-aleatoric decomposition via structured synthetic priors. arXiv:2605.06413
- Braun, S., Jordan, M. I., Bach, F., & Holzmüller, D. (2026). EpICL: Epistemic tabular foundation models for full Bayesian inference. arXiv:2612.04473
- Cohn, D. A., Ghahramani, Z., & Jordan, M. I. (1996). Active learning with statistical models. *Journal of Artificial Intelligence Research*, 4, 129–145.
- Depeweg, S., Hernández-Lobato, J. M., Doshi-Velez, F., & Udluft, S. (2018). Decomposition of uncertainty in Bayesian deep learning for efficient and risk-sensitive learning. *ICML*.
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.
- Hofman, P., Sale, Y., & Hüllermeier, E. (2024). Quantifying aleatoric and epistemic uncertainty with proper scoring rules. arXiv:2404.12215
- Holzmüller, D., Zaverkin, V., Kästner, J., & Steinwart, I. (2023). A framework and benchmark for deep batch active learning for regression. *JMLR*, 24(164), 1–81.
- Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011). Bayesian active learning for classification and preference learning. arXiv:1112.5745
- Kang, J. (2021). Low-rank method to fasten the inference of Gaussian process. STAT 243 lecture notes.
- Lahlou, S., Jain, M., Nekoei, H., Butoi, V. I., Bertin, P., Rector-Brooks, J., Korablyov, M., & Bengio, Y. (2023). DEUP: Direct epistemic uncertainty prediction. *TMLR*.
- Ma, J., et al. (2024). TabDPT: Scaling tabular foundation models on real data. arXiv:2410.18164
- Purucker, L., Tschalzev, A., Erickson, N., Blayer, G., Holzmüller, D., Arazi, A., Pfefferle, A., Tajjar, M., Varoquaux, G., & Hutter, F. (2026). Beyond IID: How general are tabular foundation models, really? *NeurIPS*.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). TabICL: A tabular foundation model for in-context learning on large data. *ICML*.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026a). TabICLv2: A better, faster, scalable, and open tabular foundation model. arXiv:2602.11139
- Qu, J., Hudovernik, V., Jurkovič, M., Lorenz, C., Holzmüller, D., Lopez, F., Gordeev, D., Nitta, A., Bendias, R., Wong, A., Jain, V., Kothapalli, V., Titericz Junior, G., Leskovec, J., & Fey, M. (2026b). NVIDIA Kumo Tabular: Pushing the accuracy–efficiency frontier for tabular prediction. arXiv:2611.23001
- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*, ch. 2. MIT Press.
- Sener, O., & Savarese, S. (2018). Active learning for convolutional neural networks: A core-set approach. *ICLR*.
- Thomas, V., et al. (2024). Retrieval & fine-tuning for in-context tabular models (LoCalPFN). *NeurIPS*. arXiv:2406.05207

---

### Appendix — why realized-task truth instead of an oracle

The alternative was to compare against the **posterior-averaged** truth $\bar T=\mathbb E_{\tau\mid D}[\,\cdot\,]$, $T\in\{A,E(q_m)\}$, computed by an oracle: an exact posterior over tasks given each context.

- **What the oracle would buy.** A per-query target with no scatter (§4.5), allowing per-query comparisons and $R^2$.
- **What it costs.** A posterior for every (toy rung, $n$) on T1 and every (toy, cell) on T2: hours per posterior, its own Monte Carlo validation, and a noise prior forced onto a grid. On the real data of T3–T6 it is not available at all.
- **Why the realized truth is enough.** Tasks are drawn from a fixed prior and every estimate is a function of $(D,x_*)$, so the realized truth averages exactly to $\bar T$ given the context (§4.5). T2's cell means over many toys therefore give the same answer as the oracle would, at zero cost, and T3–T6 rank or average realized losses, which need no oracle.
- **What is given up.** Per-query exactness and $R^2$. On T1 nothing is given up: the task is fixed and known, so the truth is exact per query.
