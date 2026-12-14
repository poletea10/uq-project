# Score-Based Uncertainty Decomposition for Tabular Foundation Models

**Research proposal — TabUD / TFM final thesis** · Pol Gàlvez Casasús · revised 14 December 2026

> **Legend.** **TBD** marks a part whose design has not been decided yet. Rejected alternatives are stated where they explain a decision; they are not options.

---

## 1. The idea

### 1.1 The problem in one paragraph

A Tabular Foundation Model is a Prior-Data Fitted Network (PFN) specialised to tables: a transformer pretrained on synthetic datasets that, given a labelled table $D$ and a query $x_*$, outputs the posterior predictive distribution (PPD) $q_\theta(y \mid x_*, D)$ in one forward pass (Müller et al., 2021; Qu et al., 2026a). The PPD mixes two different kinds of uncertainty: not knowing *which task* generated $D$ (**epistemic**, reducible with more or better context) and the noise *inside* that task (**aleatoric**, irreducible). They call for different actions — collect more data versus accept the limit or change the measurement — and a single total-uncertainty number hides which one is being faced. The split cannot be recovered from the PPD alone (Bergna et al., 2026), but whoever owns the synthetic generator can supervise it directly.

### 1.2 Objectives

1. **Decompose** predictive uncertainty into aleatoric and context-epistemic components, for an interpretable UQ.
2. **Evaluate** if the use of decoupled components may help improve predictive performance (RMSE and/or proper scoring rules).

Both start from **TabICLv2** (Qu et al., 2026a): a PFN with a 999-quantile regression head trained with pinball loss, pretrained only on the graph-based SCM prior (`graph_scm`). **Scope: regression scored with CRPS.** The classification instantiation (Brier score) is out of scope for the thesis timeline, although theoretically viable.

### 1.3 How

```
                 ┌──► PPD q_θ           (unchanged TabICLv2 quantile head)
 table D, x* ──► TabICLv2 ──► Â         (aleatoric entropy head)        WP1–WP2
                 └──► Ê_dir             (epistemic / divergence head)
                                   │
                                   ▼
             pick the context rows that most reduce Ê_dir(x*)           WP3 (T6, proof of concept)
             (instead of the k nearest neighbours)
```

### 1.4 Contributions

| # | Contribution | WP |
|---|---|---|
| C1 | **Direct Epistemic Uncertainty Prediction (DEUP) for In-Context Learning.** A repurposing of Lahlou et al.’s (2021) method adapted for Tabular Foundation Models, where In-Context Learning is used (i.e. the model works on a prior over tasks and there is no per-dataset training needed). | 2 |
| C2 | **Scoring-rule-general supervision.** A supervised uncertainty decomposition for TFMs that does not change the PPD’s head performance and is not restricted to end-node Gaussian noise, unlike Bergna et al.’s (2026) approach. | 1–2 |
| C3 | **Exact conditional replicates from the graph prior.** They come from an “observed cut” of TabICLv2’s own prior, which makes the supervision targets exactly unbiased. | 1 |
| C4 | **Epistemic-guided context retrieval.** Selecting context by informativeness for the query rather than by feature-space proximity (cf. Thomas et al., 2024; Ma et al., 2024) | 3 (proof of concept) |

### 1.5 Work packages

| WP | Title | Question | Output |
|---|---|---|---|
| **WP0** | Project design and documentation | — | Literature review, project design documents, Project Proposal and Work Plan |
| **WP1** | Decomposition rule and prior (§2) | Which decomposition do we train on, and how does the prior give exact targets for it? | The decomposition rule with unbiased estimators of both terms, and the observed-cut prior, validated by the difficulty-match gate |
| **WP2** | Architecture and training (§3) | Can TabICLv2 learn $\hat A$ and $\hat E_{\text{dir}}$ from generator supervision? | The UQ heads of TabUD (arms A and B), the training pipeline, the trained checkpoints of the sweep, and learning rates chosen on validation |
| **WP3** | Evaluation and ablation study (§4) | Where do the models put aleatoric and epistemic uncertainty against closed-form truth, do the estimates rank real errors, and do they guide data selection? | Six tests (T1–T6): T1–T3 compare the state-of-the-art models on their split, T4–T6 test the usefulness of TabUD's split, and T6 is the proof of concept of epistemic-guided context retrieval; the final model, chosen with T3; the ablation study |
| **WP4** | Thesis report and academic paper | — | Thesis report, presentation slides, paper draft |

WP0 and WP4 are design and documentation work and have no section in this proposal.

---

## 2. WP1 — Decomposition rule and prior

WP1 fixes what the model must learn: a decomposition rule whose two terms both have unbiased estimators (§2.1–§2.5), and a prior generator that gives exact i.i.d. replicates of $y$ at a query, so that the estimators can be computed on every training task (§2.6). Its output is the training target of WP2, and the decomposition is the one every WP3 test measures.

### 2.1 Entropy and divergence of a proper score

Let $S(F, y)$ be a proper scoring rule in loss orientation (lower is better; Gneiting & Raftery, 2007). Following Hofman et al. (2024):

$$
e(G) = \mathbb{E}_{Y\sim G}\,[S(G,Y)] \qquad\qquad d_S(F,G) = \mathbb{E}_{Y\sim G}\,[S(F,Y)] - e(G) \;\ge 0
$$

- **Entropy** $e(G)$: the score you still pay *even when your forecast is exactly the truth* $G$ — the irreducible floor.
- **Divergence** $d_S(F,G)$: the *extra* score you pay for forecasting $F$ when the truth is $G$.

### 2.2 Splitting a forecast's expected score

For a query $x_*$ and context $D$, let $\tau$ be the task (everything the generator sampled) and $p_\tau(\cdot\mid x_*)$ its true conditional law. For **any** forecast $q$, the expected score splits exactly into

$$
\underbrace{\mathbb{E}_{\tau\mid D}\,\mathbb{E}_{Y\sim p_\tau}[S(q,Y)]}_{\text{expected score of } q}
\;=\;
\underbrace{\mathbb{E}_{\tau\mid D}\big[e(p_\tau)\big]}_{A:\ \text{aleatoric (irreducible risk)}}
\;+\;
\underbrace{\mathbb{E}_{\tau\mid D}\big[d_S(q,p_\tau)\big]}_{E(q):\ \text{epistemic (excess risk)}} .
$$

- $A$ is the score we would get if we knew the true task. It does not depend on the predictor.
- $E(q)$ is what we pay on top because we do not know the task. It **is** predictor-dependent.
- If $q$ is the exact Bayesian PPD, the left side equals $e(q)$, recovering the familiar form *total = aleatoric + epistemic*. Non-negativity of $E$ follows from concavity of $e$; no Gaussian assumption is needed anywhere.

**In plain words.** Picture the PPD as a weighted mix of task laws. Aleatoric is the spread of the true task law; epistemic is the extra cost of not knowing which law in the mix is the true one.

### 2.3 Instantiations

| Score | Entropy $e(p)$ | Divergence $d_S(p', p)$ |
|---|---|---|
| Log (class.) | $-\sum_k p_k\log p_k$ | $\mathrm{KL}(p\Vert p')$; epistemic term $= I(Y_*;\tau\mid x_*,D)$ |
| Brier (class.) | $1-\sum_k p_k^2$ (Gini impurity) | $\sum_k (p_k-p'_k)^2$ |
| **CRPS (regr., primary)** | $\tfrac12\,\mathbb{E}_F\lvert X-X'\rvert$ | $\mathbb{E}\lvert X-Y\rvert-\tfrac12\mathbb{E}\lvert Y-Y'\rvert-\tfrac12\mathbb{E}\lvert X-X'\rvert$, $X\sim F,\ Y\sim G$ |

**Why CRPS fits TabICLv2.** Substituting $y=Q(\alpha)$ gives $e_{\mathrm{CRPS}}(F)=\int_0^1\alpha(1-\alpha)\,dQ(\alpha)$, a closed-form $O(K)$ sum over the 999 sorted quantiles. So $e(q_\theta)$ is computed directly from the existing head, with no binned output and no convolution. Useful special case: $e_{\mathrm{CRPS}}(\mathcal N(\mu,\sigma^2))=\sigma/\sqrt\pi$.

### 2.4 Unbiased estimators from replicate draws

Given $R\ge2$ i.i.d. draws $y^{(1)},\dots,y^{(R)}$ from $p_\tau(\cdot\mid x_*)$ (how to obtain them: §2.6):

| | Entropy | Unbiased estimator $\hat t_A$ |
|---|---|---|
| CRPS | $\tfrac12\mathbb{E}\lvert Y-Y'\rvert$ | $\dfrac{1}{R(R-1)}\displaystyle\sum_{r<s}\lvert y^{(r)}-y^{(s)}\rvert$ |
| Brier | $1-\sum_k p_k^2$ | $\dfrac{1}{R(R-1)}\displaystyle\sum_{r\neq s}\mathbb 1\{y^{(r)}\neq y^{(s)}\}$ |

The expected score of a forecast is estimated by the plain Monte Carlo average, so the excess-risk target is

$$
\hat t_E \;=\; \frac1R\sum_r S\big(q,\,y^{(r)}\big) \;-\; \hat t_A .
$$

With $R=2$ and CRPS, $\hat t_A=\tfrac12\lvert y^{(1)}-y^{(2)}\rvert$. The log score has no unbiased entropy estimator, which is one more reason to work with CRPS (or Brier).

**Why noisy targets are fine.** A squared-error loss converges to the *conditional mean* of its target. If the target is unbiased, the minimiser is exactly the quantity of interest ($A$ or $E$) however noisy each single target is. More replicates only reduce variance and speed up convergence; they do not move the optimum.

### 2.5 Supervision targets

Both targets come from §2.4 and need only $R\ge2$ i.i.d. draws of $y$ at each query from the true task law (training uses $R=16$, validation $R_{\text{val}}=128$):

$$
\hat t_A=\frac{1}{R(R-1)}\sum_{r<s}\lvert y^{(r)}-y^{(s)}\rvert, \qquad
\hat t_E=\frac1R\sum_r S\big(q_\theta,y^{(r)}\big)-\hat t_A .
$$

Both are exactly unbiased, so a squared-error loss converges to $A$ and to $E(q_\theta)$ respectively. The PPD is frozen (§3.2), so the replicates are used only by the UQ heads. $e(q_\theta)$, $S(q_\theta,y^{(r)})$ and the WP3 truth all use the same CDF built from the quantiles, otherwise $\hat r$ (§3.5) picks up a constant offset.

A lot of inspiration comes from the method and results given in Lahlou et al.’s (2021) paper.

### 2.6 The prior: exact replicates by an observed cut

#### Why the original prior cannot be used directly

In `graph_scm` (Qu et al., 2026a), random vectors are sampled at root nodes and propagated through a random DAG. Each feature reads **a subset of a node's dimensions**; the unread dimensions stay unobserved, and *that* is the prior's only source of noise (no node-level Gaussian noise is added). Many node functions are dense maps that blend all input coordinates, so the hidden dimensions that create the noise are entangled with the features. There is no clean way to "freeze $x$ and rerun with fresh noise".

**Formally.** Write $X=\Phi_\theta(U)$ and $y=\Psi_\theta(U,V)$, where $U$ is randomness shared between $X$ and $y$ and $V$ reaches $y$ only. An exact replicate requires first drawing $U$ from the *abduction posterior* $p_\theta(U\mid\Phi_\theta(U)=x)$ (Balke & Pearl, 1994), which for arbitrary nonlinear graphs may be intractable. Freezing the root dimensions that are ancestors of $x$ under-reports the noise; using nearest neighbours as replicates gives a bias that grows with dimension. Both were rejected.

#### The observed cut

Keep the feature generator's mechanism, and make the observed $X$ the **only** frozen-side input to a second, `graph_scm`-style target graph with its own private noise:

$$
X=\Phi_\theta(U_1)\ \ (\texttt{graph\_scm}\text{ mechanism}), \qquad y=\Psi_\theta(X,U_2), \qquad U_1\perp U_2 .
$$

Then nothing has to be inferred from $X$: $p_\theta(y\mid X=x)$ is the law of $\Psi_\theta(x,U_2)$ with $U_2$ at its ordinary marginal. **Replication = hold $X$, redraw $U_2$, rerun the target branch.**

```
 U1 ──► [ X-graph: graph_scm mechanism ] ──► X (observed columns)
                    │ feature-hosting nodes
                    ▼
        [ X-input nodes: node function of their parent value = observed post-converter columns ] ─┐
                                                          (deterministic in X)                     ├─► [ Ψθ: graph_scm-style DAG ] ──► y
        [ private noise roots ] ── U2: the only randomness, redrawn per replicate ─────────────────┘
```

The target graph $\Psi_\theta$ copies `graph_scm` as closely as possible:

- **Same DAG sampler, size range and node functions** as the $X$-graph (Cauchy DAG, 2–32 nodes, tabicl's node functions); tabicl's pruning keeps only the ancestors of $y$.
- **$X$-input nodes are the $X$-graph's feature-hosting nodes.** A random subset of them (mirroring `subsample_feature_nodes`) is placed on random DAG positions whose incoming edges are cut. The **observed post-converter values** of the columns read from the host node, recomputed from the observed (outlier-clamped) columns, are the node's **parent value**, never part of a root: the node is an ordinary non-root `graph_scm` node (tabicl's `RandomNodeFunction`: a random multi-input function of the block into LogInt(1, 32) latent dims, then standardization, importance weights, L2 normalization and node importance). It is a deterministic function of $X$, so $y$ depends on $U_1$ only through $X$. For the two categorical modes whose write-back is a latent value (`neighbor_id`, `softmax_id`), the observed category's center or embedding is used instead.
- **Private roots.** Every other parentless node draws random points, as `graph_scm`'s roots do. They are $U_2$, the **only** randomness of the target graph: as in `graph_scm`, randomness enters only at roots (node noise off). Their noise is lowered, as calibrated by the difficulty-match gate below: outputs scaled by 0.1 and LogInt(1, 16) dims instead of LogInt(1, 32).
- **No noise-ancestor requirement.** Only the graph check below constrains the target graph. When no private root is an ancestor of $y$, $y$ is an exact deterministic function of $X$ ($A=0$), the cut's counterpart of `graph_scm`'s near-deterministic tasks (about 60% of accepted stage-1 tasks, 62% of the validation bank's tasks). The design, its calibration and its gate results are in `experiment1_uq_heads/training_design.md` (task construction, "The observed-cut prior").
- $y$ is read from a random non-input node with the usual converter; $y$-warping follows `disallow_y_warping`.

| | |
|---|---|
| **Preserved** | $X$'s generating mechanism (same DAG sampler, node functions, converters, warping and cross-feature correlations). $y\mid x$ stays a non-Gaussian, heteroscedastic pushforward built from the same function classes |
| **Not identical** | $X$'s distribution. (1) The $X$-graph is sampled with no $y$ node; in `graph_scm`, $y$ takes part in node assignment, pruning and the graph check, so the graphs and column placements that occur differ. (2) The predictability filter runs on the cut $y$, so accepted $X$ is conditioned on a different acceptance event. (3) `ensure_iid=True`, whereas TabICLv2 was pretrained with `ensure_iid=False`. The difficulty-match gate below checks that the shift is small in practice |
| **Given up** | (1) Latent confounding between $X$ and $y$. (2) Anti-causal features: in `graph_scm` features can be descendants of the $y$ node, while in the cut $X$ is never downstream of $y$. No WP3 test measures what these cost (§5, risks) |
| **Cost** | One extra pass of the target graph over the query rows gives one replicate for every query at once, so $R$ replicates cost $R$ passes of a small graph per dataset. The passes are kept separate (not one pass over rows tiled $R$ times) so that every replicate runs through identical float32 kernels and the $U_2$-independent part of $y$ is bit-identical across replicates |

**Implementation requirements.**

- Set `ensure_iid=True`, so that transforms are not fitted on the rows they transform.
- Cache task-level objects in `RandomNodeFunction._fit` (root point law, feature-importance weights, node importance). Only the private noise may be redrawn.
- Split post-processing into `fit` / `apply` and apply the observed dataset's constants to every replicate. Targets must live in the same units the model predicts in. Concretely, $y$'s transform (outlier clamp at mean ± 4σ, then standard scaling, as in TabICLv2) is fitted once on the full pool's $y$, before any split manipulation, and applied unchanged to every replicate. Clamped replicates are then i.i.d. draws from the clamped task law the PPD approximates, so $\hat t_A$ stays unbiased. Never refit per replicate and never clip the targets themselves.
- Fix `PYTHONHASHSEED` in every sampling job.
- Assert bit-identical $X$ across replicates. This is the only correctness guard the construction needs.

**Task filtering.** TabICLv2 pretrains only on tasks that pass its filters (about 25 % of stage-1 regression tasks are rejected), so our tasks pass the same filters, applied to whole tasks before the split and the replicates (a rejected task is redrawn from scratch):

- *Graph check*, adapted: applied to the **target graph**, resampled until at least one $X$ input is an ancestor of $y$ (the $X$-graph has no $y$ node).
- Non-finite target-graph inputs reject the task: an $X$-graph latent can be NaN while its observed column is finite (e.g. a category index), and `graph_scm` would reject that dataset too, since the NaN reaches its $y$.
- *Constant columns* removed; a task with no feature left is rejected.
- *Predictability test* as in TabICLv2: an ExtraTrees model must beat the mean-label baseline out-of-bag (p < 0.05).
- *Trivial-task test* off, so that the near-deterministic $A\approx0$ end is learned.
- Non-finite $y$ or replicate values reject the task.

The same filter is used for the training stream and the validation bank, and the rejection rate is logged per stage; if it is much higher than TabICLv2's, tune the target graph's noise scale, not the filter. The stage-1 training stream and the validation bank (30.6%) sit slightly above the gate's 30% bound; this is an accepted, documented deviation (`training_design.md`).

**Difficulty-match gate (prior level, before training).** Generate matched banks of cut tasks and unmodified `graph_scm` tasks (same row and feature counts, plain i.i.d. context–query split, no carved regions for this test only). On each task compute the frozen TabICLv2 forecast on the queries (CRPS, and $R^2$ of its median) and ExtraTrees held-out $R^2$ on the same split. Per stage the gate requires: (1) a cut rejection rate in 5–30%; (2) a matching difficulty profile, i.e. ExtraTrees $R^2$ quantiles q10–q90 within 0.10 of `graph_scm`'s; (3) an in-domain check: in equal-count bins of ExtraTrees $R^2$, the median of $R^2(\text{TabICLv2})-R^2(\text{ExtraTrees})$ agrees between the priors (within 0.05 or overlapping bootstrap CIs; top, saturated bin not gated), which tells a harder slice of the prior (same advantage of the backbone) from a slice outside its domain (advantage lost). CRPS quantiles and two-sample tests are reported, not gated. If the gate fails, **tune the target graph's private-root noise** (scale and number of dims), **not the filters**, and rerun. The configuration and tolerance used are recorded in the training documents (`experiment1_uq_heads/scripts/00f_difficulty_match.py`).

**Known caveat.** TabICLv2's rejection filters discard near-unpredictable datasets, truncating the high-aleatoric tail the head is trained on. The empirical distribution of $\hat t_A$ is logged and reported.

#### Audits

- **Estimator audit (before training).** First, a hand-made prior $x=f(a)$, $y=g(x)+s(x)\,b$, with $b\sim\mathcal N(0,1)$ and $a\perp b$, where $e_{\mathrm{CRPS}}=s(x)/\sqrt\pi$ is known. Check $\hat t_A$ over the deterministic ($s=0$), homoscedastic ($s=\sigma$) and heteroscedastic ($s=e^{\alpha x}$) cases, averaging over a few hundred queries per level. Then run $\hat t_A$ on the observed-cut prior and report the zero-mass fraction, the spread of the non-zero part, and its variation across $x$ within a task. This helps us make sure that the aleatoric entropy estimator works as expected in a MC limit. The evaluation (WP3) runs the estimator checks once (on the toy rungs, plus the replicate estimator of $E$ against a deliberately wrong Gaussian forecast), so both phases can cite them.

---

## 3. WP2 — Architecture and training

### 3.1 What this work package does

1. Design the **architecture** of the $\hat A$ and $\hat E_{\text{dir}}$ heads: two arms, A and B (§3.6).
2. Build the **training pipeline**: task construction from the WP1 prior, the curriculum and a synthetic validation bank (§3.7).
3. **Train** both heads on TabICLv2 over a sweep of learning rates and loss exponents (§3.7).
4. **Choose the learning rates** of each configuration on the validation bank (§3.8). The final model is chosen in WP3 (§4.11).

The full design of WP1 and WP2 lives in `experiment1_uq_heads/training_design.md`; how it is built and run lives in `experiment1_uq_heads/training_protocol.md`.

### 3.2 The heads

$e(q_\theta)$ is not learned; it is computed in closed form from the quantile head (§2.3). Two scalar heads are added on top of the **frozen** TabICLv2 regressor. In arm A (§3.6) both read $h_*$, the representation the quantile decoder reads (the post-final-LayerNorm output of the ICL transformer at the query row, 512-d); in arm B they read the same quantity recomputed by a trainable fork:

$$
\hat A(x_*,D)=\mathrm{softplus}\big(a_\theta(h_*)\big),\qquad
\hat E_{\text{dir}}(x_*,D)=\mathrm{softplus}\big(b_\theta(h_*)\big).
$$

Each head has its own trunk, mirroring the quantile decoder: `Linear(512→1024) → GELU → Linear(1024→1) → softplus`. Separate trunks keep the noisier $\hat t_E$ gradients from degrading $\hat A$.

- **Why softplus.** It resolves values spanning orders of magnitude (the backbone check shows $E$ from $10^{-4}$ to $10^{0}$) and keeps squared-error gradients from exploding. The non-negativity is correctly specified: $\hat t_A\ge0$ and $\mathbb E[\hat t_E\mid x_*,D]=\mathbb E_{\tau\mid D}[d_S(q_\theta,p_\tau)]\ge0$. Its cost is a weak gradient on small outputs, which the loss exponent of §3.3 addresses.
- **No coupling to $e(q_\theta)$, and no gate.** A coupled form, $\hat A=e(q_\theta)\cdot\mathrm{softplus}(z)$ with a soft penalty $\mathrm{ReLU}(\hat A-e(q_\theta))^2$, is rejected. Coupling would (1) contaminate the amortization-gap estimate (§3.5) and (2) tie both heads to a value that does not always follow the true divergence: the backbone check shows $e(q_\theta)$ misses it in sparse-context intervals.
- **Units.** Both heads live in TabICLv2's internal z-normalized $y$ units; multiplying by the context s.d. gives raw units exactly, since CRPS entropy and divergence are positively 1-homogeneous.

**Why $h_*$ alone: the link to DEUP.** DEUP's error predictor needs *stationarizing features* of $(x,\text{dataset})$: a density estimate, a model-variance estimate and a seen-bit (Lahlou et al., 2023, §3). In a PFN the dataset conditioning is built in: $h_*$ is a function of $(x_*,D)$, since the query attends to every context row, so it is a learned proxy for all three (how many relevant rows were attended to; a near-exact match with a context row; the spread of the forecast, of which $e(q_\theta)$ is a deterministic function). Whether $h_*$ actually kept what the split needs is tested by the comparison of arms A and B (§3.6).

### 3.3 Loss and training

$$
\mathcal L=\overline{\,w\,\big(\hat A-\hat t_A\big)^2\,}+\overline{\,w\,\big(\hat E_{\text{dir}}-\hat t_E\big)^2\,},\qquad w=\big(\mathrm{sg}[e(q_\theta)]+c\big)^{-p},\qquad p\in\{0,1\},
$$

averaged over query rows, with one value of $p$ per head pair. The pinball loss is absent because the PPD is frozen, and the heads share no parameters.

- **Stop-gradient** on $q_\theta$ inside $\hat t_E$ and inside $w$, so the target and the weight are fixed functions of the frozen forecast.
- **Why a weight is safe.** A weight depending **only on $(x_*,D)$** leaves the minimiser at the conditional mean of the target; it only changes how finite capacity trades errors across inputs.
- **$p=0$:** every query counts equally in absolute units, so large-value queries dominate (target noise also scales with the quantity itself).
- **$p=1$:** low-spread queries are up-weighted in proportion to $1/e(q_\theta)$. With softplus, a small output responds to its input in proportion to the output itself, so the squared-error gradient at a query is about $2(\hat A-\hat t)\,\hat A$ and small values are almost never corrected under $p=0$. On the low end the output is about $e(q_\theta)$, so a weight of $1/e(q_\theta)$ gives that factor back. It matters wherever the low end is read: the epistemic fraction $\lambda$ (§3.4), $\hat E$ on a log axis (T1), and $\hat A\approx0$ on toy rung 0.
- **The floor $c$ is fixed at 0.1** (z-normalized $y$ units) and stored in the validation bank's manifest. The largest weight is $1/c=10$, queries with $e(q_\theta)$ well below 0.1 share roughly that weight (about 6 times that of a typical noisy query), and $w$ runs from 10 down to about 1.7. The bank median of $e(q_\theta)$ is not used as $c$: $e(q_\theta)$ over the bank is bimodal (q25 $5\cdot10^{-4}$, median $0.013$, q75 $0.25$; 62% of the bank's tasks are deterministic), the median falls in the gap, and 88% of the queries below it come from deterministic tasks. With $c=0.013$ the largest weight would be 79, about 35 times a typical noisy query's, so the deterministic tasks would dominate the $p=1$ loss.
- **Both values are trained.** The validation metrics cannot choose between them, because each weighting favours the run trained with it; the choice is made with T3, the epistemic-ranking PRR (§4.11). $p=1$ pairs start (output bias) at the weighted mean target, the best constant under their loss.
- **No forecast degradation** by construction: for arm A the PPD is bit-identical to TabICLv2, arm B's fork feeds only the heads, and no $\lambda_E=0$ warm-up is needed.
- $\hat E_{\text{dir}}$ is **checkpoint-specific**: its target moves with $q_\theta$, so it must be re-fitted after any backbone change. $\hat A$ has no such dependence.
- Squared error only: no log-space regression, no quantile or absolute-error loss, and **never clip targets at zero**. Each of these breaks the conditional-mean argument of §2.4.

> **TBD — remaining training-recipe questions.** Real-data continued pretraining (RealPFN-style fine-tuning) and its ordering relative to head training. Unfreezing is settled by the arms of §3.6.

### 3.4 What a user reads off

| Quantity | Meaning | Units |
|---|---|---|
| $e(q_\theta)$ | How spread out is the forecast? | units of $y$ |
| $\hat A$ | How much of it would remain with infinite data from this task? | units of $y$ |
| $\hat E_{\text{dir}}$ | How much score would I save if I knew the true task law? | score units |
| $\lambda=\hat E_{\text{dir}}/(\hat A+\hat E_{\text{dir}})$ | Epistemic fraction: share of the forecast's expected score that is reducible; scale-free, for comparison across datasets | — |

> **Note on $\lambda$.** Since $\hat A+\hat E_{\text{dir}}$ estimates the expected score of $q_\theta$ (§2.2), $\lambda\in[0,1]$ holds by construction, even when $\hat E_{\text{dir}}$ exceeds $e(q_\theta)$ because the PPD is off. The alternative $\lambda=\hat E_{\text{dir}}/e(q_\theta)$ is rejected because it does not stay in $[0,1]$.

### 3.5 Amortization error — TBD

Two epistemic estimates are available: the subtraction $e(q_\theta)-\hat A$ and the direct $\hat E_{\text{dir}}$. Their difference

$$
\hat r=\big(e(q_\theta)-\hat A\big)-\hat E_{\text{dir}} \;\longrightarrow\; e(q_\theta)-e(q)-d_S(q_\theta,q)
$$

vanishes when the network's PPD equals the ideal PPD $q$, so it measures how far the amortization is from exact Bayes at that query. It is logged for every TabUD run, and the uncoupled head design (§3.2) keeps it uncontaminated.

> **TBD:** whether $\hat r$ is reported, how it is used (diagnostic, flag, evaluation axis), and whether it is useful at all.

### 3.6 Architecture — the two arms

Pinball pretraining only asks $h_*$ to encode the posterior *predictive* (a mixture of task laws), whereas the decomposition needs the posterior *over tasks* (Bergna et al., 2026, Prop. 1). Nothing forced $h_*$ to keep what tells "a mix of sharp laws" from "one wide law". Two arms measure how much that matters: A reads $h_*$ as it is, B gives the heads trainable access to the backbone's last blocks, at a higher cost. Whether B's extra access buys anything is itself a finding about what PFNs keep when they amortize the posterior.

| Arm | What the heads read | Backbone |
|---|---|---|
| **A** (default) | $h_*$ through the MLP trunks of §3.2. Tests whether the split is present in $h_*$ | Fully frozen; PPD identical to TabICLv2. Nothing upstream of the heads trains, so one job's backbone pass feeds many head pairs, and the validation bank's $h_*$ is cached once per job |
| **B** | A trainable copy of the last $k=2$ ICL-transformer blocks and final LayerNorm, initialised from the pretrained weights, re-attending to the context (all rows) under the UQ loss and feeding only the heads | Originals stay frozen and keep feeding the decoder, so the PPD is bit-identical and B starts exactly where A ends. Unlike Bergna et al., who unfreeze shared layers and change the PPD. Costs about $k/12$ extra compute in training and at every inference; no penalty pulls the fork towards its pretrained weights |

**Comparing arms needs no ground truth.** On held-out cut-graph tasks, $\mathbb E[(\hat A-\hat t_A)^2]=\mathbb E[(\hat A-A)^2]+\text{target-noise variance}$, and the noise term is identical across arms, so a lower validation loss *is* a lower true error. The final choice between arms is made with T3 (§4.11).

> **Ablation (only if the first experiments fail).** Append one stop-gradient scalar, the standardised $\log e(q_\theta)$, to the trunk input. It adds no information but hands the trunk DEUP's variance feature ready-made.

### 3.7 Training procedure

Following TabICLv2's meta-training logic: one training example is a whole synthetic task; an infinite stream of fresh tasks, a fixed step budget, **no early stopping**, and a fixed validation bank used only to *compare* runs and checkpoints.

**Task construction.** The split is built on $X$ first and $y$ is drawn last. Each task mixes three query types, built from an enlarged pool so that the context sees the carved regions only through the rows deliberately returned to it:

| Query type | Share | Construction |
|---|---|---|
| i.i.d. | 70 % | TabICLv2's ordinary random split |
| kNN hole | 15 % | Rows nearest a random centre are carved out of the context; queries are drawn from them |
| Extrapolation | 15 % | Rows extreme along a random direction in standardised $X$ space are carved out of the context; queries are drawn from them |

Hole and tail sizes are drawn per task (log-uniform, up to $0.2N$), so queries cover a range of divergences. In addition, 5 % of query slots get their $x$ overwritten by a context row's $x$ (a fresh $y$ is drawn), teaching the low-divergence end (cf. DEUP's seen-bit); the effective mix is 66.5 / 14.25 / 14.25 / 5.

**Thinned regions.** A context is rarely either full or empty around a query: regions with a few rows are where "is this spread noise or lack of data?" is hardest, and they are what context retrieval and active learning operate on. So each carved region (the extrapolation tail and the kNN hole) is independently **empty** (none of its rows enters the context) or **thinned** with probability ½ each: a quarter of the tasks have both regions empty, a quarter only the tail thinned, a quarter only the hole thinned, a quarter both thinned. A thinned region returns

$$
r=\max\big(1,\operatorname{round}\big(\rho\,(\text{region size}-\text{its queries})\big)\big),\qquad \rho\sim\text{log-uniform}[0.05,0.2],
$$

of its non-query rows, chosen uniformly, to the context (log-uniform because the effect of density is roughly multiplicative). A region with no non-query row is always empty. All sizes are drawn before generation, so with tail size $T$, hole size $k$ and query budgets $m_{\text{ext}}$, $m_{\text{hole}}$ the pool size

$$
P=N+(T-m_{\text{ext}}-r_{\text{ext}})+(k-m_{\text{hole}}-r_{\text{hole}})
$$

is known in advance, and the i.i.d. remainder supplies $n_{\text{ctx}}-r_{\text{ext}}-r_{\text{hole}}$ context rows, so the context is exactly $n_{\text{ctx}}$ rows and the queries exactly $m$. Queries carry one of six types: `iid`, `hole`, `hole_thinned`, `extrapolation`, `extrapolation_thinned`, `duplicate` (a region with returned rows gives the `_thinned` type).

Every split decision (carving, thinning, duplicates, subsampling) depends only on $X$ and on random numbers independent of $y$, so the posterior over the $y$-law given the manipulated context is unchanged and the targets keep their meaning; selecting on $y$ would break this and is never done. The mixture only decides where head capacity is spent, not the minimiser.

**Subsampled pass in stage 1.** Stage-1 contexts are 30–90% of 1,024 rows, so about 307 rows at least, while T1, T3 and T6 use 64–256 (and T5's small budget starts at 20). So in stage 1 every task is used twice in its step: the **full pass** (the task as built) and a **subsampled pass**, the same task with its context reduced to $n'$ rows, $n'$ log-uniform in $[64,n_{\text{ctx}}]$, one $n'$ per micro-batch group, rows dropped uniformly at random (which keeps the relative density of thinned regions); queries and replicates are unchanged. $\hat t_A$ is identical in both passes; $\hat t_E$ is recomputed from the subsampled forecast. In the subsampled pass, a duplicate whose source row was dropped takes its source row's type (`iid`, or its region's type), and a thinned region with no returned row left becomes empty. A stage-1 step is 32 tasks and 64 forwards, and the loss averages over the query rows of both passes. Besides covering small contexts, the pass shows the heads the same query under two contexts of the same task, i.e. how the excess changes with the amount of context. Two things to know: below about 307 rows TabICLv2's forecast is off its pretraining range, and $\hat E_{\text{dir}}$ is trained on the frozen forecast as it is, so it should learn the larger excess; and the subsampled pass has a context fraction below 30%, which is harmless because in TabICL a query attends to context rows only (a gate checks that a query's forecast is the same alone or among $m$ queries). Stages 2 and 3 have one pass per task.

**Two task priors.** *Carved* is the design above, used by every sweep run. *i.i.d.* is TabICLv2's plain random split only (no tail, hole, thinning or duplicates; $P=N$), trained only for the winning configurations' ablation (§4.11). Both use the subsampled pass, so the ablation isolates the carving. The i.i.d. prior draws the same task distribution, not the same tasks.

**Curriculum** (TabICLv2's three stages), batch of 32 tasks (half of TabICLv2's 64, to halve the wall time per step; gradient accumulation in stages 2–3), AdamW with a cosine schedule restarted per stage (1% warm-up):

| Stage | Steps | Rows $N$ per task | Context fraction | Head LR | Fork LR (B) |
|---|---|---|---|---|---|
| 1 | 30,000 | 1,024 | 30–90 %, plus the subsampled pass (down to 64 rows) | `lr` | `fork_lr` |
| 2 | 8,000 | 400–10,240 | ≈80 % | `lr`/8 | `fork_lr`/8 |
| 3 | 1,200 | 400–60,000 | ≈80 % | `lr`/40 | `fork_lr`/40 |

Stage 1 has 30,000 steps because in earlier runs more steps did not give a significant improvement. The run totals 39,200 global steps.

**Validation.** A fixed bank of 2,000 tasks, built with the carved prior (thinning and duplicates included), $R_{\text{val}}=128$ replicates, seed disjoint from every test:

| Bin | Rows $N$ | Context fraction | Tasks |
|---|---|---|---|
| Small | Uniform in 256–1,024 | exactly 80 % | 1,000 |
| Medium | 1,024–10,240 (log-uniform) | 79–81 % | 600 |
| Large | 10,240–60,000 (log-uniform) | 79–81 % | 400 |

Every run, carved or i.i.d., is validated on this same bank. The MSE, xMSE (replicate noise removed) and skill of $\hat A$ and of $\hat E_{\text{dir}}$ are logged separately, per query type (the six above) and per context-size slice (`n_le256`, `n_256-512`, `n_512-1K`, `n_1K-4K`, `n_4K-16K`, `n_16K-60K`), under **both weightings** ($p=0$, and $p=1$ with the weighted mean target as constant baseline), whatever the run was trained with, so $p=0$ and $p=1$ runs compare fairly on either. Reference lines (noise floor, constant baseline, and the **e(q) proxy**, the best predictor that sees only $e(q_\theta)$) are computed for both weightings. On the bank the e(q) proxy reaches skill 0.70 on the aleatoric target but only 0.12 on the epistemic one: the forecast's spread tracks the noise, not its own error, which is the gap the heads must fill. The full bank is evaluated at global steps 5,000, 10,000, …, 30,000, 34,000, 38,000, 38,600 and 39,200 (the middle and end of stages 2 and 3), and a 64-task mini-bank (the first 64 small tasks) every 250 steps. Each head pair keeps its latest checkpoint and its best-$\hat A$ and best-$\hat E_{\text{dir}}$ checkpoints, chosen under the pair's own weighting (checkpoint selection, not early stopping). In B the heads share the fork, so both heads are logged at both checkpoints to expose trade-offs.

**Sweep** (seed 0; the seed fixes both task stream and head initialisation). Head LR $\in\{3\cdot10^{-4},10^{-3},3\cdot10^{-3}\}$ for both arms; for B also fork LR $\in\{10^{-5},3\cdot10^{-5},10^{-4}\}$; $p\in\{0,1\}$ for both. All are stage-1 values; stages 2–3 follow the fixed ratios of the table above.

| Arm | Head LR | Fork LR | $p$ | Prior | Configurations |
|---|---|---|---|---|---|
| A | 3e-4, 1e-3, 3e-3 | — | 0, 1 | carved (i.i.d. for the winner) | 6 |
| B | 3e-4, 1e-3, 3e-3 | 1e-5, 3e-5, 1e-4 | 0, 1 | carved (i.i.d. for the winner) | 18 |

**Job layout.** In A nothing upstream of the heads trains, and $p$ only changes a head's loss, so one job per (prior, seed) runs the backbone once per step and feeds all six independent head pairs, each with its own optimizer and schedule (the backbone forward is almost all of the compute). B needs one job per configuration, since the fork changes the forward pass and $p$ changes the fork's gradients: 18 jobs. One job runs stages 1 → 2 → 3 in sequence. The A job runs first; the B jobs follow once the WP3 tests are written and their baselines run, since nothing in between depends on them.

### 3.8 Learning-rate selection

Within each (arm, $p$, prior) cell, the LR is picked by the pooled validation MSE under that cell's own weighting: per head in A (the heads are independent), as a whole configuration in B (sum of the two heads' MSE, each relative to A's at the same $p$). The four carved winners (A and B, $p=0$ and $p=1$) are the candidates that WP3 chooses the final model from (§4.11).

---

## 4. WP3 — Evaluation and ablation study

### 4.1 What this work package does

1. **Convert** every model's output to aleatoric and epistemic CRPS entropy with one standardisation layer (§4.2).
2. **Show** where each model puts aleatoric and epistemic uncertainty against closed-form truth: on one curated 1-D function built for the paper's main figure (T1), and across the whole grid of local data density × local noise (T2).
3. **Compare** the models' split on real data: whether each model's epistemic estimate ranks the realized gain from more data (T3).
4. **Explore the usefulness of TabUD's split on its own:** whether $\hat A+\hat E$ ranks the forecast's realized loss better than its own spread (T4), whether $\hat E$ picks useful points to label (T5, active learning), and whether $\hat E$-guided context retrieval beats k-NN for a single query (T6, the proof of concept of epistemic-guided context retrieval).
5. **Choose** TabUD's final model with T3, and run the **ablation study** (§4.11).

**Two groups of tests.** T1–T3 compare the state-of-the-art models on the quality of their split. Each model is graded against its **own** forecast (its own realized excess on T1–T2, its own gain from more context and its own oracle on T3), so a model with a stronger base forecaster does not win by default; this matters because the baselines sit on different backbones (§4.10). T4–T6 measure a forecast's error, which mixes the base model with the uncertainty signal, so they are run as **matched comparisons** inside TabUD: the same frozen forecast, with rules that differ only in the score they use. T4 is also TabUD-only for a structural reason: for every model whose split is a member-wise projection (§4.2), $\hat A+\hat E=e(q_m)$ by construction.

T1–T2 ask *"is the number right?"*; T3–T4 ask *"does the number rank the errors it claims to predict?"*; T5–T6 ask *"does the number lead to good decisions?"*.

| # | Test | Question | Ground truth | Models | Output |
|---|---|---|---|---|---|
| T1 | Toy set | Where does each model put $\hat A$ and $\hat E$ on one curated function? | Closed form | Heteroscedastic GP, Dec-ICL, KumoL-Epi, TabUD | Figures |
| T2 | Error heatmap | Are $\hat A$ and $\hat E$ right across local data density and local noise? | Closed form | Heteroscedastic GP, Dec-ICL, KumoL-Epi, TabUD | Heatmaps |
| T3 | Epistemic-ranking PRR | Does $\hat E$ say which predictions would improve with more data? | Realized CRPS gain | Dec-ICL, KumoL-Epi, TabUD | Table + curves |
| T4 | Forecast-error-ranking PRR | Does $\hat A+\hat E$ rank the forecast's loss better than its own spread? | Realized CRPS | TabUD | Table + curves |
| T5 | Active learning | Does picking pool points by $\hat E$ make the forecast improve faster? | Test-set performance | TabUD (random, k-center, $e(q)$, $\hat E$, $\hat A$ rules) | Curves + tables |
| T6 | Context retrieval | Does $\hat E$-guided retrieval beat k-NN for a given query? | Realized CRPS and RMSE | TabUD | Tables |

T1 and T2 are the visual results; T3–T6 are the thorough evaluation on real data. T3 also selects TabUD's final model, since it's a thorough test on real data that also allows for model comparison (§4.11). WP3 trains nothing: its test code is written while WP2's trainings run, and the TabUD rows are filled once WP2's candidates are ready. The row set, the toy function and every test's grid and constants are fixed before the first run; the two recorded deviations (the context-size grid and toy rung 3) are stated in `evaluation_protocol.md` §1. The execution details (constants, seeds, figure layouts, adapters) live in `evaluation_protocol.md`.

### 4.2 What is measured

Every model outputs a predictive distribution $q_m$, as a set of members or as a CDF. From it we read

$$
\hat A = \text{mean member entropy}, \qquad \hat E = e(q_m) - \hat A ,
$$

and compare:

- $\hat A$ against the **true aleatoric entropy** $A=e\big(p_\tau(\cdot\mid x_*)\big)$ of the realized task.
- $\hat E$ against the **realized excess** $E(q_m)=\mathbb{E}_{Y\sim p_\tau}[S(q_m,Y)]-A$: the CRPS that the model's *own* forecast actually pays above the irreducible floor.

The epistemic ground truth is therefore **model-specific** (§2.2): each model is judged on whether it knows its own error, not on distance from a shared Bayes reference. TabUD's $\hat E_{\text{dir}}$ is trained to target exactly $E(q_\theta)$ (§3.2), and in every test its epistemic estimate is the head itself; $e(q_\theta)-\hat A$ is not used for TabUD.

**Why $e(q_m)-\hat A$ is a fair estimator of the realized excess for the baselines.** One could say that $e(q_m)$ is not the forecast's expected score under the true law, so why should $e(q_m)-\hat A$ match the realized excess? Nobody has the true law at test time, including our head: every model can only *predict* its excess from $(x_*,D)$. A Bayesian-style model holds candidate task laws $F_m$ with weights $w_m$ and forecasts their mixture $q_m=\sum_mw_mF_m$. Averaging the excess over its own belief, and using that the expected score is linear in the law of $Y$,

$$
\sum_m w_m\,\mathbb E_{Y\sim F_m}\big[S(q_m,Y)\big]=e(q_m),
\qquad\text{so}\qquad
\sum_m w_m\,d_S(q_m,F_m)=e(q_m)-\hat A .
$$

So $e(q_m)$ is the model's own prediction of its expected score, $\hat A$ its prediction of the floor, and $e(q_m)-\hat A$ exactly its prediction of its excess (non-negative by concavity of $e$): the standard total-minus-aleatoric decomposition (Hofman et al., 2024; for the log score, the mutual information of BALD, Houlsby et al., 2011; Depeweg et al., 2018). If the members are the exact posterior over tasks, it equals $\mathbb E_{\tau\mid D}[d_S(q,p_\tau)]$, precisely what $\hat E_{\text{dir}}$ converges to under squared error, so both estimators aim at the same quantity in the same units. What differs is how the prediction is formed: the baselines derive it from their own posterior, ours is learned from realized excess (DEUP's idea; Lahlou et al., 2023). A misspecified posterior misses its own bias; that gap is what the tests show, not an artefact of the conversion. The worked example and the limits of the argument are in `evaluation_protocol.md`.

**The standardisation layer.** Every baseline reduces to a weighted family of predictive CDFs $\{(w_m,F_m)\}$:

$$
\hat A=\sum_m w_m\,e(F_m), \qquad e_{\text{tot}}=e\Big(\sum_m w_mF_m\Big), \qquad \hat E=e_{\text{tot}}-\hat A\ \ge 0 .
$$

One entropy kernel, $e_{\mathrm{CRPS}}(F)=\int F(1-F)\,dt$, serves every model. **Project member-wise:** never convert an already-aggregated variance split into entropy units, since $\mathrm{Var}=\mathbb E[\sigma^2]+\mathrm{Var}[\mu]$ is additive in variance and $\sigma/\sqrt\pi$ is not. The truth code and every adapter's conversion are unit-tested against closed forms before any model is run.

**Native scores where only a ranking matters.** Dec-ICL's and KumoL-Epi's native splits are variances (§4.10). On T1–T2 they are projected as above, since a variance cannot be drawn against a CRPS truth. On T3, where only the ordering of test points matters, the main table uses their native variances, which is what the models were built and evaluated with; the CRPS projection is the appendix check.

### 4.3 T1 — Toy set

One **fixed, curated** 1-D function on $[-5,5]$, fixed context draws, three noise settings (rungs 0–2), plus an extra EpICL-style rung on the same function without its gap part (rung 3):

$$
y = f(x) + \sigma(x)\,\varepsilon,\qquad \varepsilon\sim\mathcal N(0,1).
$$

- **The function.** $f$ is a low-rank GP (28 Gaussian bumps, width 0.3, unit prior s.d.; Rasmussen & Williams, 2006) plus a **gap part**: narrow bumps (width 0.1, s.d. 1.25) that exist only inside the sparse strip $[1,4]$, similar to DEUP paper's Figure 1. The dense regions carry no hint of the gap's higher frequency, so a model that infers smoothness from the data it sees is confidently wrong in the gap: posterior variance misses misspecification bias, while excess risk includes it (Lahlou et al., 2023).
- **Curation.** The seed is chosen by the user by trial-and-error, checking if there is a visible gap structure with a non-obvious curve, then frozen. Rungs 0–2 use this $f$; rung 3 uses its base part alone, from the same seed (the same low-rank GP without the gap part), so its bump frequency is the same everywhere.
- **Context and queries.** Contexts are drawn once at $n=4096$ and nested over $n\in\{64,256,1024,4096\}$; we predict on 200 evenly spaced queries. The grid starts at 64 because the heads are trained on contexts down to 64 rows (§3.7).
- **Truth** is closed form and exact per query: $A=\sigma(x_*)/\sqrt\pi$, $E(q_m)=\int(F_m-\Phi)^2dt$.

| Toy rung | Context | Noise | Question it asks |
|---|---|---|---|
| 0 | 13× sparser on the strip $[1,4]$ | $\sigma\equiv0$ | Does $\hat E$ rise in the sparse strip with $\hat A\approx0$? |
| 1 | As rung 0 | $\sigma\equiv\sigma_0\approx0.25$ | Does gap detection survive noisy surroundings? |
| 2 | As rung 0 | $\sigma_0$ outside, $\approx6\sigma_0$ on the *noise strip* $[-3.5,-1.5]$ | Can it *attribute* uncertainty correctly when noise and data density vary independently? |
| 3 (extra; $f$ without its gap part) | Uniform on $[-4,4]$ except an empty hole $[-1,1]$ | $\sigma(x)=(x+5)/10$, from 0 at $x=-5$ to 1 at $x=5$ | Does $\hat A$ follow a noise ramp into data-free regions while $\hat E$ rises in the hole and in both extrapolation bands? |

Toy rungs 0, 1 and 2 share the function, the context and the noise draws; the sparse strip holds about 2, 8, 32 and 128 points over the $n$ grid, about 13 times sparser than its surroundings. **Toy rung 3** is an extra rung, added after EpICL was published, that reproduces the setting of its Fig. 1 (Braun et al., 2026): a centred empty hole, no data beyond the support on both sides, and noise that starts at 0 and grows with $x$. Its function has no gap part, so the rung tests the context geometry and the noise ramp rather than the harder gap. Its three data-free regions test attribution at three noise levels: nearly noiseless on the left, the noisiest on the right, the hole in between.

**What to expect.** Each rung is read as "does $\hat E$ follow $E(q_m)$?", never as "does $\hat E$ match rung 0?", since the model's error $E(q_m)$ differs with the context and the noise. Under the excess-risk definition $E$ also grows with the noise at equal density, so on rung 2 the noise strip is high-$A$ *and* raised-$E$, and on rung 3 $E$ rises gently across the dense regions. The rung-2 test is whether $\hat A$ rises only in the noise strip and $\hat E$ is higher in the gap than in the noise strip. The realized excess of one function is jagged; a correct $\hat E$ is a smooth curve through it (§4.5), so a match in level and shape is the expected good result, not a point-by-point match.

**Figures.**

- **Appendix:** one three-row figure per (model, toy rung) for rungs 1, 2 and 3: 12 figures. Rows: context and forecast; $A$ vs $\hat A$ with total $e(q_m)$; realized $E(q_m)$ vs $\hat E$ on a log axis, with a small legend naming each model's estimator ($e(q_m)-\hat A$ or the $\hat E_{\text{dir}}$ head). Columns: $n$. Rung 0 is run and saved as the floor test, but not drawn.
- **Paper:** two 2×4 figures at $n=1024$, one for rung 2 and another for rung 3; both are drawn and one is chosen at the end. Columns: heteroscedastic GP, Dec-ICL, KumoL-Epi (labelled "EpICL"), TabUD. Row 1: context and forecast. Row 2: all uncertainty curves on one linear axis (true $A$, $\hat A$, $e(q_m)$, realized $E(q_m)$, $\hat E$), which share units since all are CRPS entropies or divergences.

It is an illustration for the paper, not a grade: one function cannot support calibration claims. The toy function is closer to the heteroscedastic GP's and Dec-ICL's function classes than to TabUD's prior, rung 3 is KumoL-Epi's own showcase setting, and TabUD is the only model trained on exactly this score-based target (which is the method, not a bias of the test). We state all three.

**Backbone check (runs first).** TabICLv2 is run on all rungs and $n$ to confirm the backbone behaves sensibly on this input, with pass criteria fixed beforehand on rungs 0, 1 and 2: (1) CRPS outside both strips at most $1.5\times$ the heteroscedastic GP's; (2) on rung 0, total $e(q_\theta)$ in the sparse strip at least $2\times$ that outside; (3) on rung 2, total $e(q_\theta)$ in the noise strip at least $2\times$ that outside. It doubles as the motivating figure: the single total rises in both strips and says nothing about which is which.

### 4.4 T2 — Error heatmap

T1 shows a few situations on one function. T2 fills in the whole grid: for every combination of local data density and local noise, it shows whether each model's $\hat A$ and $\hat E$ are too high, right, or too low. The strips of T1 are cells of this grid.

**Construction: a probe strip.** Each toy function (the toy generator's base family on $[-5,5]$, a fresh draw per toy, no gap part) has a fixed background and one strip of width 2 at a random position. The cell sets the strip's local density (0, 2, 8, 32, 128 context points) and local noise s.d. (0, 0.125, 0.25, 0.5, 1); only queries inside the strip are scored. The surroundings of the strip, the function, the background context and the noise draws are shared by every cell of a toy, so a cell's value is not confounded by what lies around it. 20 toys, the same for every model (500 NUTS fits for the heteroscedastic GP).

**Truth.** Closed form per query, as in T1: $A=\sigma(x_*)/\sqrt\pi$ and $E(q_m)=\int(F_m-\Phi_\tau)^2dt$, the model's own excess.

**Cell value.** For each model, quantity and cell,

$$
\text{value}=\log_2\frac{\text{mean estimate}}{\text{mean truth}},
$$

with means over all toys and queries of the cell. The colour scale saturates at ±3, but each cell prints its unclipped value, so a large error still reads as its size. The mean is taken before the ratio, so the scatter of §4.5 averages out; in the $\sigma=0$ row a fixed floor of 0.01 is added to both means for $\hat A$. The value is relative to each model's own truth, so it does not depend on how good the model's forecast is.

**Figures and reading.** Signed colour, red = too high, white = correct, blue = too low; each model uses the estimator of §4.2. **Paper:** the four $\hat E$ heatmaps, one per model. **Appendix:** $\hat A$ and $\hat E$ for every model. A model that reads sparse data as noise is red in the left columns of its $\hat A$ panel and blue in the same cells of its $\hat E$ panel; a model that decouples correctly is white in both. The grid, the distributions and the floor are fixed before the first run and not tuned afterwards.

### 4.5 The epistemic scatter and the performance ceiling

No estimator can predict the realized excess of a single task exactly. The same context $D$ is compatible with many tasks, each with a different true law at the query. Tasks are drawn from a fixed prior, so

$$
\mathbb E\big[E(q_m)\mid D,x_*\big]=\bar E(D,x_*)=\mathbb E_{\tau\mid D}\big[d_S(q_m,p_\tau)\big],
$$

and $\bar E$ is the best any estimate, a function of $(D,x_*)$, can do. The realized value is $\bar E$ plus a zero-mean deviation that the context cannot resolve: the **scatter**. If it were predictable from the context, the forecast itself could be corrected with it.

The scatter is of the same order as the quantity itself: for a calibrated Gaussian forecast its coefficient of variation lies between 0.72 (deterministic task) and 1.41 (noise-dominated task), and with a coefficient of variation CV the best possible squared error is $\mathrm{CV}^2/(1+\mathrm{CV}^2)$ times the target's second moment. A perfect estimator therefore has a skill well below 1; on WP2's validation bank the ceiling of the pooled $\hat E$ skill is bracketed between 0.44 and 0.64 (`training_design.md`, validation section). Lahlou et al. (2023, Fig. 6c and App. D) meet the same limit and report observed over achievable correlation.

What it means for each test: in T1 a smooth $\hat E$ through a jagged truth is the good result; T2 compares means, where the scatter averages out; in T3–T4 the oracle ordering uses each point's realized gain or loss, which no score can know, so a perfect epistemic score still has a PRR well below 1. How far below depends on the dataset and on the forecast's error structure, so PRR values are compared between scores on the same dataset, and their mean over datasets is a summary read with the per-dataset rows.

### 4.6 T3 — Epistemic-ranking PRR

**Question.** Does a model's epistemic estimate tell which of its predictions would improve with more data? This is what "epistemic" means operationally, and it gives an epistemic ground truth on real data without replicates. Each model predicts every test point with a small context and with the full one, and its improvement

$$
\Delta_i=\mathrm{CRPS}\big(q_i^{\text{small}},y_i\big)-\mathrm{CRPS}\big(q_i^{\text{full}},y_i\big)
$$

is ranked. In expectation $\Delta_i$ is the excess with the small context minus the excess with the full one; the aleatoric term cancels, so $\Delta$ measures reducible error only. Each model's $\Delta_i$ comes from its own two forecasts and is ranked against its own oracle.

**Construction.** The 16 BeyondArena datasets of §4.8's large budget, 5 seeds, a test set of 20 % of the rows. Small context = 256 rows; full context = the other 80 % of the rows. Scores from the small-context forward only: each model's epistemic score against its total, i.e. TabUD's $\hat E_{\text{dir}}$ against $e(q_\theta)$, Dec-ICL's latent variance $v_{\text{epi}}$ against $v_{\text{tot}}$, and KumoL-Epi's $\sigma_e^2$ against $\sigma_t^2$ in the main table, with $e(q_m)-\hat A$ against $e(q_m)$ for Dec-ICL and KumoL-Epi as the appendix check (§4.2). Sorting by a score, highest first, the rejection curve after rejecting the first $k$ points is the summed $\Delta$ of the retained points divided by the total count (rejected points contribute 0). Random rejection and the oracle ordering (by $\Delta_i$) are the references, and

$$
\mathrm{PRR}=\frac{AU_{\text{random}}-AU_{\text{score}}}{AU_{\text{random}}-AU_{\text{oracle}}},
$$

with $AU$ the area under each curve: 1 is the oracle ordering, 0 is random, negative is worse than random.

**Outputs.** A table of absolute PRRs: rows are the datasets plus their mean, columns are Dec-ICL, KumoL-Epi and TabUD, each with two sub-columns (epistemic score, total). It shows which model ranks reducible error best and, within each model, what the split adds over its own total. One illustrative dataset's rejection curves for TabUD (oracle, $\hat E_{\text{dir}}$, $e(q_\theta)$, random) go in the paper to show what PRR measures; all curves go in the appendix.

**Reading notes.** $\Delta_i$ can be negative for single points, and it is a difference of two noisy losses, so absolute PRR values will be low (§4.5). Each model ranks against its own oracle, so a stronger forecaster does not win by default, but the reachable PRR depends on the forecast's error structure, which differs between backbones; the within-model gap is read alongside the absolute values for that reason. The 256-row contrast is a choice, and the result may depend on it. T3 also selects TabUD's final model (§4.11).

### 4.7 T4 — Forecast-error-ranking PRR

**Question.** Do TabUD's two heads together predict how large the forecast's loss will be, better than the forecast's own spread does? $e(q_\theta)$ is what the forecast expects to pay if it is right about itself; $\hat A+\hat E_{\text{dir}}$ is the learned estimate of what it actually pays (the expected score of $q_\theta$, §2.2). Both score the same forecast and the same errors. The observed loss on real data includes noise, so total uncertainty is the right ranker of it, which is why the sum is used. The baselines are not run: for every model whose split is a member-wise projection, $\hat A+\hat E=e(q_m)$ by construction, so they have one ranker, not two.

**Construction.** The datasets, splits and seeds of T3. Context = the full context; queries = the test set; one raw forward of TabUD, the route the heads were trained on. Per test point, the loss is $\ell_i=\mathrm{CRPS}(q_i,y_i)$ and the scores are $s_i^{\text{tot}}=e(q_i)$ and $s_i^{\text{dec}}=\hat A_i+\hat E_i$; rejection curves and PRR as in T3, with $\ell_i$ in place of $\Delta_i$ (rejected points go to an oracle and contribute 0).

**Outputs.** A table with the datasets (and their mean) as rows and the PRR of $\hat A+\hat E$ and of $e(q)$ as columns (mean ± s.d. over seeds); the caption gives their paired difference. Curves per dataset in the appendix.

**Expectation, stated before running.** The two scores differ only where the backbone is wrong about itself, so the gap on ordinary splits may be small.

### 4.8 T5 — Active learning

**Question.** Does picking the pool points TabUD is most epistemically uncertain about make its forecast improve faster than the alternatives? It checks whether $\hat E_{\text{dir}}$ *helps decisions*, not whether it is correct, which is what epistemic-guided retrieval relies on.

**Protocol.** The pool-based protocol of Holzmüller et al. (2023), with real labels, at the two budgets of Braun et al. (2026, §4.2.1, App. I.2), on the BeyondArena regression datasets (Purucker et al., 2026) they select, with datasets cut to at most 20K rows:

| Budget | Datasets | Start | Acquisition | End | Pool / test |
|---|---|---|---|---|---|
| Small | 31 | 20 labels | One point at a time, 100 steps | 120 labels | 300 / 300 rows |
| Large | 16 (at least 10K rows) | 256 labels | Batches of 64 | 4,352 labels | the rest of 80 % / 20 % of the rows |

5 seeds per dataset, with splits stored and shared across rules (and, on the large set, with T3, T4 and T6). At each step the predictor, TabUD's frozen forecast with the current labelled set as context, scores the pool; the rule picks the next point or batch; no training. The same forecast scores every rule's labels, so only the acquisition differs, as in Braun et al. (2026, App. I.2). The small budget starts below TabUD's training range (64 rows); it is kept to match Braun et al., and stated with the results.

| Rule | Picks |
|---|---|
| Random | Uniformly from the pool |
| k-center | Greedy farthest-first traversal in input space (Sener & Savarese, 2018): each pick is the pool row farthest from the labelled rows and the rows already picked, as in Braun et al. (2026, App. I.1.3). No model, labels or test inputs: it fills the largest empty region first |
| $e(q)$ | The largest total spread $e(q_\theta)$ |
| $\hat E$ | The largest $\hat E_{\text{dir}}$ |
| $\hat A$ (negative control) | The largest $\hat A$; it chases noise, so it should be the worst rule. Always run and saved; shown in figures and tables optionally |

$\hat E$ against $e(q)$ on the same forecast is the matched comparison that carries the claim; k-center is the distance-only control (if $\hat E$ only matches it, the head acts as a distance-to-data detector). Every rule scores pool points one by one: TabUD outputs marginals only, so the integrated variance reduction of Braun et al. (Cohn et al., 1996), which needs a joint covariance, is out of reach. This is uncertainty sampling, the rule of Bergna et al. (2026, §5.3).

**Reporting**, per budget: learning curves of mean log CRPS and RMSE against the number of labels (Braun et al., 2026, Fig. 4); the error relative to random along the budget, and its average along the budget over datasets with 95 % intervals (their Fig. I.1, Tables I.1–I.2); and, in the appendix, a final-step table per rule, metric and dataset (Bergna et al., 2026, Table 2).

**Expectation, stated before running.** Uncertainty sampling is a weak rule in both reference papers (Braun et al., 2026, Table I.1; Bergna et al., 2026, Table 8). The claim to make is $\hat E$ against $e(q)$, not a large margin over random.

> **TBD — dataset list.** The exact 31 and 16 dataset names and task ids, from Braun et al. (2026, Table H.1) and their code, and whether their code exposes its splits.

> **TBD — HPO/BO tests.** Left out: the ranking tests, active learning and context retrieval are the most informative tests of whether $\hat E$ guides data selection.

### 4.9 T6 — Context retrieval

**Question.** For one query and a fixed starting context: given an extra labelled pool and a budget of $N$ rows, which selection rule gives the best forecast at that query? It compares greedy selection by the reduction of $\hat E_{\text{dir}}$ at the query with the common k-NN retrieval (Thomas et al., 2024; Ma et al., 2024) and with random selection. It is the proof of concept of epistemic-guided context retrieval (C4): the objective below, solved greedily at inference only, on a TabUD checkpoint with no extra training. Building such retrieval into a model is further work (§6).

**Why epistemic-guided retrieval.** A PFN's prediction depends on which rows are in its context. Current retrieval methods pick the $k$ nearest neighbours of the query in feature or embedding space (Thomas et al., 2024; Ma et al., 2024). That is a *proxy* for "reduce uncertainty at the query", and a limited one: neighbours cluster, and clustered context is redundant. If the local structure is a trend, the informative rows are *spread out*, not *near*. A distance criterion cannot express that; an epistemic criterion can.

**The objective.** With a supervised epistemic estimate, the real objective becomes available:

$$
S^\star=\arg\min_{S\subseteq D,\ |S|\le B}\ \hat E_{\text{dir}}(x_*,S).
$$

$\hat E_{\text{dir}}$, the excess score of the model's own forecast, is what changing the context actually moves. The general idea is greedy and per query, in the spirit of BALD-style acquisition (Houlsby et al., 2011) but with labels already known:

```
pool D, query x*  →  score each candidate by the drop in Ê_dir(x*) if it were added
                  →  add the best row  →  repeat until the budget B is reached
```

**Set-up.** The 16 datasets and splits of the large budget, 5 seeds; starting context $S_0$ = the same 256 initial rows; a 1,000-row pool with labels known; 200 test queries; budgets $N\in\{16,64,256\}$.

| Method | Rule |
|---|---|
| Start only | $S_0$, no additions (reference, appendix) |
| Random | $N$ random pool rows, the same for all queries |
| k-NN | The $N$ pool rows nearest to $x_*$ in standardized $X$ (reference of the main table) |
| $\hat E$-greedy | Below |
| $e(q)$-greedy | Same procedure with $e(q)$ as the score (control: is the gain due to the epistemic head or to the greedy search?) |
| Whole pool | $S_0$ + all 1,000 rows (reference, appendix) |

**$\hat E$-greedy.** 8 rounds, adding $b=N/8$ rows per round. In each round, for each query: build a shortlist of 64 candidates from the remaining pool (the 32 nearest to $x_*$ and 32 drawn uniformly at random); for each candidate $c$, read $\hat E_{\text{dir}}(x_*,S\cup\{c\})$; add the $b$ candidates with the lowest value to $S$. 512 small forwards per query at any budget. The shortlist is mixed because a nearest-only shortlist would let $\hat E$ do no more than reorder k-NN's picks, contradicting the reason for the test (informative rows may be spread out, not near), while a random-only one would almost never contain the nearest rows and would handicap $\hat E$ against k-NN, which sees the whole pool.

**Fallback: a shortlist that grows with the budget.** At $N=256$, $b=32$ is half the shortlist, so a head that cannot separate candidates could take the 32 nearest rows every round and reproduce k-NN. If at $N=256$ the share of picks from the random half is near zero and $\hat E$-greedy is within noise of k-NN, both greedy methods are rerun with $\max(64,8b)$ candidates per round, half nearest and half random (2,048 forwards per query at $N=256$).

**Metric and reporting.** Realized CRPS at the query averaged over the 200 queries, and the RMSE over them; never $\hat E$ itself. **Main table:** rows $N$; columns random, $e(q)$-greedy and $\hat E$-greedy, each with CRPS and RMSE; cells are the error relative to k-NN, $100\cdot(\text{metric}/\text{metric of k-NN}-1)\,\%$, averaged over seeds and then datasets with a 95 % interval. The ratio removes the datasets' different scales, and k-NN, the reference, has no column. **Appendix:** per dataset, the absolute CRPS and RMSE of every method, including start only and whole pool. Reported alongside: the share of selected rows from the random half of the shortlist (near zero means $\hat E$ behaves like k-NN, a finding in itself, and it decides the fallback), and exhaustive scoring of the whole pool for 20 queries, to show what the shortlist loses.

**Resolution check before building.** Adding one row to 256 may move $\hat E$ by less than the head can resolve. For a few queries, look at the spread of $\hat E(x_*,S\cup\{c\})$ over candidates; if it is flat, score blocks of 8 rows instead of single rows.

**Cautions, stated with the results.** (1) *Selection sees the labels*: the heads' targets are valid because every training split rule looks at $X$ only (§3.7), whereas greedy selection uses each candidate's label through the forward pass, so $\hat E$ can be biased low on the chosen context; this is why the metric is the realized loss. (2) *The whole-pool line may win*: TabICLv2 takes tens of thousands of context rows, so a small budget is artificial at these dataset sizes. (3) The checkpoint must be one trained with the subsampled stage-1 pass (§3.7), which shows the heads how the excess of the same query changes with the amount of context.

### 4.10 Models and their converters

| Model | What it is | Native output | $\hat A$ | Total $e_{\text{tot}}$ |
|---|---|---|---|---|
| **Heteroscedastic GP** (PyMC) | A classical Bayesian baseline: two latent GPs, $\mu(x)$ and $\log\sigma(x)$ (the latter with a learned constant mean), sparse GP (40 inducing points), fitted by NUTS on each context | $S$ posterior draws of $(\mu(x_*),\sigma(x_*))$ | $\frac1S\sum_s\sigma_s/\sqrt\pi$ | entropy of the $S$-Gaussian mixture |
| **Dec-ICL** (Bergna et al., 2026) | TabICL (Qu et al., 2025), last two layers fine-tuned on a synthetic prior with an explicit latent signal and Gaussian noise; the generator's $f(x_*)$ and $\sigma^2(x_*)$ supervise two heads. Open weights | A latent-signal head (999 bins over the noiseless $f(x_*)$) and an aleatoric variance $\hat\sigma^2$, convolved into the predictive. Native split: $v_{\text{epi}}$, $v_{\text{tot}}=v_{\text{epi}}+\hat\sigma^2$ | $\hat\sigma/\sqrt\pi$ | $e_{\mathrm{CRPS}}$ of their observation-level predictive |
| **KumoL-Epi** (Braun et al., 2026) | The marginals of Kumo Tabular-L (Qu et al., 2026b) joined by the copula of EpICL, an epistemic TFM: a head on Kumo Tabular's trunk that emits a warped Student-t process conditioned exactly on the context labels, i.e. a joint law over the queries. Needs no training of its own. Open weights | Kumo-L's 999 quantiles (the marginal), EpICL's noise share and copula degrees of freedom. Native split: $\sigma_e^2$ (variance of the regression function under its posterior) and $\sigma_a^2=\sigma_t^2-\sigma_e^2$ | mean entropy of its members (the laws of $y$ given its mechanism), by quadrature | $e_{\mathrm{CRPS}}$ of Kumo-L's quantile CDF |
| **TabICLv2** (Qu et al., 2026a) | Released checkpoint; backbone check only | 999 quantiles | — | $e(q_\theta)$ from the 999 quantiles only |
| **TabUD** | This thesis (WP1–WP2), the final model of §4.11 | 999 quantiles, $\hat A$, $\hat E_{\text{dir}}$ | head $\hat A$ | $e(q_\theta)$; epistemic from head $\hat E_{\text{dir}}$ |

In all rows $\hat E=e_{\text{tot}}-\hat A$, except TabUD, which predicts its epistemic term directly (§3.2). Dec-ICL starts from TabICL and KumoL-Epi from Kumo Tabular-L, while TabUD is built on TabICLv2, so any gap between them mixes method, backbone and prior; the thesis says so, and it is why T1–T3 grade every model against its own forecast.

**Why KumoL-Epi and not TabICLv2-Epi.** EpICL's copula can be coupled to the marginals of any TFM, and Braun et al. (2026) also report TabICLv2-Epi. We use KumoL-Epi deliberately, as the conservative choice. EpICL's head was trained on Kumo Tabular's trunk and synthetic prior, so coupling it to TabICLv2's marginals is a transfer it was not trained for and could make it underperform for reasons unrelated to the split. KumoL-Epi is also the strongest published model of this kind: the EpICL family holds the five highest Elo scores on joint likelihood in their benchmark, and KumoL-Epi beats Kumo Tabular-L's joint likelihood on 36 of 38 BeyondArena datasets (Braun et al., 2026, §4.1). It is run with one estimator, as Braun et al. do for active learning and out-of-distribution detection.

**Which model goes in which test:**

| Model | T1 Toy | T2 Heatmap | T3 Epistemic PRR | T4 Forecast PRR | T5 AL | T6 Retrieval |
|---|---|---|---|---|---|---|
| Heteroscedastic GP | ✓ | ✓ | — | — | — | — |
| Dec-ICL | ✓ | ✓ | ✓ | — | — | — |
| KumoL-Epi | ✓ | ✓ | ✓ | — | — | — |
| TabICLv2 | backbone check | — | — | — | — | — |
| TabUD | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

In T4–T6 the total-uncertainty score $e(q_\theta)$ is read from TabUD's own forecast (the frozen TabICLv2 PPD on the heads' forward route), and random, k-center, k-NN, the oracle orderings and the start-only and whole-pool contexts are references, not models.

### 4.11 Final model and ablation study

1. **Final model, from T3.** The four candidates of WP2 (A and B, $p=0$ and $p=1$, carved prior, learning rates from §3.8) are run on T3, the epistemic-ranking PRR (§4.6), and the one with the highest PRR of $\hat E_{\text{dir}}$, averaged over the datasets (each dataset's mean over seeds), is the final model. $p=1$ is expected to win, since it improves small-value estimates. The final model is then run on every test.
2. **Seeds and ablation (appendix).** The winning configurations are rerun on seeds 1 and 2 to add error bars. The final model is compared with three counterparts, each differing in one factor (the other $p$, the other arm, the i.i.d. prior), on T2–T5, to show how each design decision affected the final performance. Learning rates are not ablated.

TabUD is run on **all tests**.

### 4.12 Deliverables

Toy-set figures for the paper (with the TabICLv2 backbone check as motivating figure); the error heatmaps of every model; the epistemic-ranking PRR table comparing the three models; the forecast-error-ranking PRR table of TabUD; active-learning curves and tables at both budgets; the context-retrieval tables; and the reusable testbeds and standardisation layer that TabUD's final model is selected and evaluated on.

---

## 5. Cross-cutting

**Benchmarks in scope:** ScoringBench (Landsgesell et al., 2026), TALENT (Liu et al., 2024), TabArena (Erickson et al., 2025).

**Dependencies.**

```
WP1 ──► WP2 ──► WP3
 │       │       └─ T3 chooses the final model (arm, p); ablation on T2–T5; T6 is the retrieval proof of concept
 │       └─ trained candidates, learning rates chosen on the validation bank
 └─ decomposition rule, unbiased targets, observed-cut prior
```

WP3's test code is written while WP2's trainings run; only running the TabUD rows waits for WP2's candidates.

**Out of scope:** a quasi-martingale coherence statistic (to directly estimate the quality of our aleatoric and epistemic entropies), prior-support scoring and directed prior expansion with the coherence statistic, and epistemic-conditioned conformal calibration.

**Open items (consolidated).**

1. Dec-ICL's and KumoL-Epi's output formats in their released code, including how KumoL-Epi exposes its copula parameters (§4.10).
2. The BeyondArena dataset list and splits of T3–T6, and whether EpICL's released code exposes its splits (§4.8).
3. Remaining training-recipe question: real-data fine-tuning and its ordering (§3.3).
4. Use of the amortization error $\hat r$ (§3.5).
5. Kill criteria per work package.

**Risks and doubts** (carried, not decided).

1. **The validation bank barely sees the smallest contexts.** Its smallest context is about 205 rows (256 rows at 80%): only 0.2% of its queries are at $n\le256$, and 64% are in the 16K–60K slice. Training goes down to 64 rows and T1 uses 64, so the effect of the subsampled pass is nearly invisible in validation. Drawing the small tasks from 80 rows up (context 64) would cover it.
2. **Model selection on the test data.** The final model and $p$ are chosen with T3, and T3 is then reported, which is mildly optimistic for TabUD's row. Either say so, or select on a fixed subset of datasets and report on the rest.
3. **Small contexts may be forgotten in stages 2–3.** The subsampled pass exists only in stage 1, and stages 2–3 train on large contexts. Watch `n_le256` and `n_256-512` at global steps 34,000–39,200; if they degrade, mix a share of stage-1-shape tasks into stages 2–3.
4. **The top learning rates.** Head LR 3e-3 may be unstable. Fork LR 1e-4 has no penalty pulling the fork towards its pretrained weights; watch its distance from the initial weights (`fork_dist_from_init`) in the first hours of the B jobs.
5. **No ground-truth test beyond 1-D.** The only "is the number right" evidence in WP3 is 1-D with Gaussian noise (T1, T2), and what the observed cut gives up (latent confounding, anti-causal features; §2.6) is not measured by any test. A reliability plot from the validation bank costs nothing and could sit in the appendix.
6. **T4 may show a small gap** (§4.7): $\hat A+\hat E$ and $e(q)$ differ only where the backbone is miscalibrated, and on ordinary splits the difference could be within noise.
7. **T3 and T6 depend on how sensitive $\hat E$ is to the context.** Both are constructions with no published reference numbers. In T3 the contrast of 256 rows against the full context is a choice, and the result may depend on it; in T6 the resolution check (§4.9) decides between single rows and blocks, and the share of picks from the random half of the shortlist decides the fallback.
8. **Uncertainty sampling is a weak active-learning rule** (§4.8): T5 may show small margins over random, and its claim is the matched comparison of $\hat E$ against $e(q)$.

---

## 6. Expected conclusions and further work

> **Provisional.** What the thesis expects to be able to claim if the WP3 results come out as hoped; to be rewritten once they are in.

**Expected conclusions.** The results would support supervised learning of the uncertainty split, with targets from the prior's generator, over splits read off a model trained only on its predictive loss, as a way to estimate the aleatoric and epistemic split that is:

- **reliable:** the split is right against closed-form truth (T1–T2) and ranks reducible error on real data at least as well as the state of the art (T3);
- **fast:** both estimates come out of the same forward pass as the forecast; the extra cost of the heads (and of arm B's fork) is to be measured and reported;
- **scalable:** the method has the same row limits as the base model, with no cubic-cost conditioning step.

It also asks for work that the thesis only starts: how the prior generator is tuned (§2.6), and which proper scoring rule the split is built on (§2.3).

**Further work.**

- **Classification**, with a proper scoring rule such as the Brier score, whose entropy and unbiased replicate estimator are already stated (§2.3, §2.4).
- **Any prior domain.** Whether the method generalizes to any prior domain, for example by using k-NN density estimation instead of a carefully tuned prior.
- **Epistemic-guided context retrieval.** The implementation of epistemic-based context retrieval in a model, for which T6 (§4.9) is the first, inference-only proof of concept.

---

## References

- Amini, A., Schwarting, W., Soleimany, A., & Rus, D. (2020). Deep evidential regression. *NeurIPS*. arXiv:1910.02600
- Balke, A., & Pearl, J. (1994). Probabilistic evaluation of counterfactual queries. *AAAI*.
- Bergna, R., Depeweg, S., & Hernández-Lobato, J. M. (2026). Decoupled PFNs: Identifiable epistemic-aleatoric decomposition via structured synthetic priors. arXiv:2605.06413
- Braun, S., Jordan, M. I., Bach, F., & Holzmüller, D. (2026). EpICL: Epistemic tabular foundation models for full Bayesian inference. arXiv:2612.04473
- CatBoost documentation. Uncertainty. https://catboost.ai/docs/en/references/uncertainty
- Cohn, D. A., Ghahramani, Z., & Jordan, M. I. (1996). Active learning with statistical models. *Journal of Artificial Intelligence Research*, 4, 129–145.
- Depeweg, S., Hernández-Lobato, J. M., Doshi-Velez, F., & Udluft, S. (2018). Decomposition of uncertainty in Bayesian deep learning for efficient and risk-sensitive learning. *ICML*.
- Erickson, N., et al. (2025). TabArena: A living benchmark for machine learning on tabular data. arXiv:2506.16791
- Fortini, S., Ng, K., Petrone, S., Rousseau, J., & Wei, S. (2026). A principled framework for uncertainty decomposition in TabPFN. arXiv:2602.04596
- Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *JRSS-B*, 69(2), 243–268.
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.
- Hofman, P., Sale, Y., & Hüllermeier, E. (2024). Quantifying aleatoric and epistemic uncertainty with proper scoring rules. arXiv:2404.12215
- Holzmüller, D., Zaverkin, V., Kästner, J., & Steinwart, I. (2023). A framework and benchmark for deep batch active learning for regression. *JMLR*, 24(164), 1–81.
- Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011). Bayesian active learning for classification and preference learning. arXiv:1112.5745
- Kang, J. (2021). Low-rank method to fasten the inference of Gaussian process. STAT 243 lecture notes.
- Lahlou, S., Jain, M., Nekoei, H., Butoi, V. I., Bertin, P., Rector-Brooks, J., Korablyov, M., & Bengio, Y. (2021, February 16). DEUP: Direct Epistemic Uncertainty Prediction. arXiv.org. https://arxiv.org/abs/2102.08501
- Lahlou, S., Jain, M., Nekoei, H., Butoi, V. I., Bertin, P., Rector-Brooks, J., Korablyov, M., & Bengio, Y. (2023). DEUP: Direct epistemic uncertainty prediction. *TMLR*.
- Landsgesell, J., Knoll, P., & Wenzel, T. (2026). ScoringBench: A benchmark for evaluating tabular foundation models with proper scoring rules. arXiv:2603.29928
- Liu, S., Cai, H., Zhou, Q., & Ye, H. (2024). TALENT: A tabular analytics and learning toolbox. arXiv:2407.04057
- Ma, J., et al. (2024). TabDPT: Scaling tabular foundation models on real data. arXiv:2410.18164
- Malinin, A., Prokhorenkova, L., & Ustimenko, A. (2021). Uncertainty in gradient boosting via ensembles. *ICLR*.
- Müller, S., Hollmann, N., Arango, S. P., Grabocka, J., & Hutter, F. (2021). Transformers can do Bayesian inference. arXiv:2112.10510
- Purucker, L., Tschalzev, A., Erickson, N., Blayer, G., Holzmüller, D., Arazi, A., Pfefferle, A., Tajjar, M., Varoquaux, G., & Hutter, F. (2026). Beyond IID: How general are tabular foundation models, really? *NeurIPS*.
- PyMC. Heteroskedastic Gaussian processes. https://www.pymc.io/projects/examples/en/latest/gaussian_processes/GP-Heteroskedastic.html
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). TabICL: A tabular foundation model for in-context learning on large data. *ICML*.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026a). TabICLv2: A better, faster, scalable, and open tabular foundation model. arXiv:2602.11139
- Qu, J., Hudovernik, V., Jurkovič, M., Lorenz, C., Holzmüller, D., Lopez, F., Gordeev, D., Nitta, A., Bendias, R., Wong, A., Jain, V., Kothapalli, V., Titericz Junior, G., Leskovec, J., & Fey, M. (2026b). NVIDIA Kumo Tabular: Pushing the accuracy–efficiency frontier for tabular prediction. arXiv:2611.23001
- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*, ch. 2. MIT Press.
- Sener, O., & Savarese, S. (2018). Active learning for convolutional neural networks: A core-set approach. *ICLR*.
- Thomas, V., et al. (2024). Retrieval & fine-tuning for in-context tabular models (LoCalPFN). *NeurIPS*. arXiv:2406.05207
