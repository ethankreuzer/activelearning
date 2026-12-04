# Thesis outline: the MC-dropout MiniMol surrogate and its UCB reward

Outline only. Eleven sections, each with a **Purpose**, numbered subsections, and a
**Conclusion**. Every subsection carries at least one table or figure; every table and figure
carries *Purpose*, *Description* and *Takeaway*. Sources are named so each number can be found
again. **Every figure the outline names now exists**: those under
`thesis/sf_activelearning/minimol_ucb_chapter/` were drawn 2026-12-03 and are organised in
folders named for the subsection they belong to, each beside the script that draws it (see that
folder's `README.md`); those under `finetune_minimol/reports/` predate this outline.

Repos: `~/activelearning` (reward, acquisition, GFlowNet arms) and `~/finetune_minimol`
(surrogate training, replays). Governing design docs: `MINIMOL_UCB_KLADDER_PLAN.md` and
`finetune_minimol/MC_DROPOUT_MINIMOL.md`.

Companion still to write: a MiniMol `K_selection.md` matching the GP arms'
`thesis/sf_activelearning/4_1_beta_tuning/K_selection.md`, which is the natural home for the
prose behind sections 8 and 10 once the ladder figures exist.

---

## 1. Why a neural-network surrogate, and why uncertainty had to come with it

**Purpose.** Establish the two reasons for investigating a neural-network surrogate: GPs are limited
in how much data they can use, and the GP was also failing at *mean prediction* rather than at
calibration. Replacing it is constrained by the acquisition's need for a variance.

**Motivation: scalability.** A main reason for the neural network is that GPs scale poorly to large
data. An exact GP can be fit on at most about 40k molecules, and the variational (ELBO) GP trains
on more only by compressing it into about 1k inducing points. A neural network trains in
minibatches with no such bottleneck, and its larger model capacity should also give a better mean
(section 1.1).

### 1.1 The GP's failure is mean capacity, not calibration

**Table 1.1 — the GP's bias on molecules it was trained on.**
*Purpose:* Show the failure is underfitting, not a held-out generalisation gap.
*Description:* `train_top` bias and R² for the variational GP under ELBO and under PLL, with the
same quantities after a log and a logit transform of the target.
*Source:* `NN_MEAN_SURROGATE_OPTIONS.md` "Context"; `SURROGATE_ELBO_VS_PLL.md`.
*Takeaway:* The top-scoring molecules are *in the training set* and are still shrunk about 50%
toward the bulk (bias −0.18 under ELBO, −0.27 under PLL, negative R²), and target transforms do
not move it (−0.20 either way). A transform-invariant, in-sample bias is the signature of
mean-capacity underfitting rather than miscalibration. A `ConstantMean` plus a stationary kernel
over frozen 512-d features has little room for a sharp non-stationary tail, so the fix belongs in
the mean function.

### 1.2 Why MC dropout

*Purpose:* State why MC dropout supplies the surrogate's uncertainty.
*Description:* Prose only, no table.
*Takeaway:* A fine-tuned MiniMol network takes over the mean, and the UCB reward still needs a
variance. The justification is MC dropout (Gal and Ghahramani, 2016): a network trained with
dropout and weight decay can be read as approximate variational inference in a deep Gaussian
process, so keeping dropout on at inference and taking the mean and spread over T stochastic passes
estimates the predictive mean and the model's uncertainty. MiniMol's trunk already carries dropout
at every layer and the surrogate is trained with weight decay 0.01, so this gives a variance with no
architectural change.
*Cite:* Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model
Uncertainty in Deep Learning. *Proceedings of the 33rd International Conference on Machine
Learning (ICML)*, PMLR 48:1050–1059. arXiv:1506.02142.

### 1.3 The acquisition's output is a reward *density*, not a selection

**Table 1.3 — the two quantities both called β.**
*Purpose:* Keep the UCB weight and the GFlowNet temperature apart; they are confused easily and
the whole of sections 4–8 depends on the distinction.
*Description:* Two rows — κ (the UCB weight, which changes *which* molecules score high) and β
(the GFlowNet temperature, which changes *how strongly* the policy prefers high scores) — with
what sets each and where each is used.
*Source:* `MC_DROPOUT_MINIMOL.md` L198–230, L489.
*Takeaway:* `log R = β · max(log a(x), floor)` makes the policy sample from `p(x) ∝ exp(β log a(x))`,
so the acquisition defines a density and the policy never argmaxes. κ reorders candidates; β only
sharpens whatever order κ produced. They are not independent — κ changes the score spread on the
prior set and therefore β — which is why β is re-derived for every κ.

**Conclusion.** The surrogate, not the acquisition, was the bottleneck: the GP was limited in how
much data it could use and in its mean capacity. MC dropout over the fine-tuned MiniMol trunk was chosen because it supplies a variance
for free from a model that already fits the mean well. The target of the whole chapter is
therefore a *reward*: a density over molecules, not a shortlist, which is what makes κ's value an
empirical question rather than a theoretical one.

---

## 2. The surrogate: data, target, and the fit sweep

**Purpose.** Fix what the model is trained on, what it predicts, and how its fit
hyperparameters were chosen, including three objectives that had to be discarded first.

### 2.1 The training set

*Assumes:* the held-out sets have already been introduced earlier in the thesis.

**Figure 2.0 — pProp and y distributions of the training set.**
*Purpose:* Show what the surrogate is trained on, on both scales.
*Description:* Two histograms of `ampc_svgpscale_300000` with log counts: pProp, with the 3.5 hit
threshold marked, and y.
*Source:* `thesis/sf_activelearning/minimol_ucb_chapter/2_1_training_set/train_distribution.png`,
drawn by `plot_train_distribution.py` beside it.
*Takeaway:* The set is 300,000 molecules drawn from the 10M library. All 3,654 molecules at
pProp ≥ 3.5 are kept (118 at ≥ 5.0, 1.2% hits in total). The rest is filled from seven 0.5-wide
pProp bands below 3.5 by farthest-point sampling on MiniMol features, with the budget split evenly
and the two bands too small for their share (2.5–3.0 and 3.0–3.5) taken whole. It is therefore
deliberately enriched in higher pProp relative to the library and is not a uniform sample. pProp
runs 0.06–7.83 (median 1.39); y runs 5.4e-6–0.666 (median 0.021) and is strongly right-skewed.

### 2.2 Why the target is normalised pProp and not `y`

*Assumes:* the reward mapping `y = g(pProp)` from pProp to binding probability has already been
presented earlier in the thesis.

*Purpose:* Argue that the surrogate predicts normalised pProp because it is the more informative
target.
*Takeaway (argument):* `g` compresses much of the pProp range into very small `y` values, so most
training molecules look nearly alike on `y`, and it turns over at pProp 6.32, so two different
docking ranks can share one `y`. pProp keeps both distinctions, and `y` can still be recovered by
applying `g` to the prediction.

**Figure 2.1 — true vs predicted `y`, pProp-trained against `y`-trained (TO DO: not yet run).**
*Purpose:* Test the claim that predicting pProp is superior.
*Description:* Two side-by-side true-vs-predicted panels on the `y` scale, same held-out set and
axes. Left: a network trained on pProp, with `g` applied to its predictions. Right: a network
trained directly on `y`. Both use the same training set, architecture and training budget, with
the same metrics printed on each panel, overall and on hits.
*Source:* none yet; the analysis has to be run.
*Expected, not measured:* the pProp-trained network is better.

### 2.3 The loss, and why batches are composed rather than shuffled

**Table 2.3 — effective sample size by hit threshold.**
*Purpose:* Justify the 3.5 threshold over the 5.0 one for anything that weights the loss.
*Description:* Group sizes, weight ratio and ESS `(Σw)²/Σw²` at candidate edges 3.0, 3.5, 4.0 and
5.0.
*Source:* design doc L645.
*Takeaway:* At 5.0 the scheme trains on an effective few hundred molecules; 3.5 keeps a learnable
positive class. This single threshold then drives the classifier, the loss weighting and the
enriched metric, so it is one decision with three consequences.

**Table 2.4 — places per 12,000-molecule batch under the stratified sampler.**
*Purpose:* Show what the sampler guarantees as the labelled tail grows across rounds.
*Description:* Places allocated to the high band at 118, 2,000 and 5,000 available hits, at
`--high-fraction 0.25`, with the four fallback rules.
*Source:* design doc L99–143; `src/batch_sampler.py`.
*Takeaway:* 25% of every batch is filled top-down from the tail, so the number of hits per batch
does not depend on how thin the tail is. The honest caveat is that no run compared this against
ordinary shuffled batches, so its benefit is assumed rather than measured.

### 2.4 Stage 1: the fit sweep

**Objective.** The sweep (Bayesian search) maximised `r2_spearman_enriched_screen`, an equal-weight
mean of two numbers measured on the 230,887-molecule screen, with pProp as the target:

objective = ½ × R²(all screen molecules) + ½ × Spearman(molecules at pProp ≥ 3.5)

R² is the unweighted coefficient of determination (`1 − SS_res/SS_tot`) and carries the
squared-error fit; the Spearman term carries the ordering in the tail, where acquisition happens.
Each run used seed 0 and one prediction pass with dropout off.

**Table 2.5 — the swept hyperparameters and their ranges.**
*Purpose:* State exactly what was searched.
*Description:* The eight swept settings, with range and sampling distribution.

| hyperparameter | meaning | range | sampling |
|---|---|---|---|
| `freeze_epochs` | epochs training the head only | 2 – 8 | uniform, integer |
| `unfrozen_epochs` | epochs training trunk + head | 8 – 40 | log-uniform, integer |
| `trunk_lr` | trunk learning rate | 2e-5 – 1e-3 | log-uniform |
| `head_lr` | head learning rate, frozen phase | 1e-5 – 3e-3 | log-uniform |
| `head_lr_unfrozen` | head learning rate, unfrozen phase | 1e-4 – 5e-3 | log-uniform |
| `w_pair` | pair-loss weight in MSE + `w_pair` × pair | 0.5 – 20 | log-uniform |
| `head_layers` | head depth | {1, 2, 3} | categorical |
| `hidden_dim` | width of every hidden layer | 512 – 2048 | log-uniform, integer |

Held fixed: 300k training set, batch 12,000 stratified with `high_fraction` 0.25, trunk / head
dropout 0.05 / 0.2, weight decay 0.01, LayerNorm head, z-scored target, cosine schedule with
`eta_min` 1e-8.

Weight decay was fixed at 0.01, above zero as MC dropout requires, because an earlier 119-trial
sweep (`cq1sov1r`) found no trend across its top 20 runs over about a 450× range (searched 1e-4 –
1e-1); that sweep used the `y` target, a different objective and different batching, so the
insensitivity is carried over rather than re-tested here.

*Source:* `finetune_minimol/MC_DROPOUT_MINIMOL.md` (second-sweep ranges);
`finetune_minimol/sweeps/bayes_surrogate_pprop_v1.yaml`; `MC_DROPOUT_MINIMOL.md`
"Stage 1 objective".
*Takeaway:* The ranges were set by judgement: no earlier run had tuned this batch size, target,
sampler and loss together. Among the top 20 runs, `w_pair` (0.50–1.40) sits near its lower bound
and `freeze_epochs` reaches its upper bound.

**Table 2.6 — the sweep's spread, and the chosen run against it.**
*Purpose:* Show both what was achievable and how flat the top was.
*Description:* Quantiles over the 84 scored runs of sweep `6b17tucr` for the objective, screen R²,
Spearman at pProp ≥ 3.5 and bias on hits; then `33upc4hk`'s 14 metrics with its rank out of 84 and
the sweep median.
*Source:* `finetune_minimol/reports/surrogate_stage1_sweep_6b17tucr.md`.
*Takeaway:* The best 12 runs span 0.0042 of objective (0.7181–0.7223) with one seed each, so the
sweep cannot separate seed noise from real differences and the top score is optimistic. `33upc4hk`
was taken at rank 6 because it ranks 2nd–5th on every *tail* metric (hit RMSE 1.1225, Spearman
≥3.5 0.6493, in-vitro RMSE 1.2520) while sitting at rank 36 on bulk R² — the right trade for a
surrogate whose job is the tail. Every run underpredicts hits, by 0.52 to 1.13 pProp, which is the
bias that reappears as the surrogate's ceiling in section 8.3.

### 2.5 Three objectives that had to be discarded first

**Table 2.7 — objective / how it failed / what replaced it.**
*Purpose:* Record that the sweep objective was wrong twice before it was right, because each
failure is a reusable lesson about metric choice.
*Description:* Three rows — average precision (identical to six decimal places under a squashing
failure, so it could never have caught it); an explicit bias penalty (selected for the behaviour
the GFlowNet reward cannot tolerate — "a trap"); and `r2_screen_uniform` read as a bulk metric
when 13.4% of the screen carries 71.4% of its total sum of squares.
*Source:* design doc §§10.14, 10.17, 10.18.
*Takeaway:* A rank-only metric hid a LayerNorm hard bound on the head's output, which a
correlation metric exposed immediately. The weighting grid then showed that the "bulk" R² term was
largely a tail term in disguise, settling the weighting at `alpha = 0`. Both failures were silent:
the loss fell and the objective looked plausible in each case.

**Conclusion.** The surrogate predicts pProp on the 300k rung with a stratified batch composition,
and its fit settings come from sweep `6b17tucr` run `33upc4hk`, chosen for tail metrics rather
than bulk R² over a top that is flat within seed noise. The objective itself had to be rebuilt
twice, so the chapter should present the final objective with its two predecessors rather than as
a given. Both held-out sets are fixed from here on, and the 230,887-molecule screen is the set
every later decision is measured on.

---

## 3. Dropout as the uncertainty mechanism, and how its rates were chosen

**Purpose.** Establish where the uncertainty comes from, that its rates were chosen on a
criterion about the *spread* rather than about fit, and how much the spread actually adds.

### 3.1 Where dropout sits in the model

**Table 3.1 — the dropout inventory, measured rather than assumed.**
*Purpose:* Show that the trunk already carried dropout everywhere, which is what makes the
Gal–Ghahramani interpretation available without an architectural change.
*Description:* Module counts and rates: 33 trunk modules at MiniMol's default 0.02 (set to 0.05),
3 positional-encoder modules at 0.1 (left untouched), and 2 head modules at 0.2 — 38 live modules
in total, re-verified in `~/activelearning` at load time.
*Source:* design doc L505–571; `MINIMOL_UCB_KLADDER_PLAN.md` §3 parity result.
*Takeaway:* Dropout is present at every depth of a 16-layer GNN, so the mask distribution touches
the whole representation rather than only a final layer. The trunk rate is kept small because
survival compounds as `(1−p)^16` with depth, while the head can take a large rate cheaply — which
is why the grid is asymmetric. That both repos count the same 38 modules at the same rates is what
rules out a silently differently-regularised model at scoring time.

### 3.2 The MC spread and the precision term τ⁻¹

**What MC dropout gives.** Following Gal and Ghahramani (2016, section 4), T stochastic passes
ŷ_t(x) give a predictive mean and a predictive variance:

mean(x) = (1/T) Σ_t ŷ_t(x)

Var[y | x] ≈ τ⁻¹ + σ²(x),  where σ²(x) = (1/T) Σ_t ŷ_t(x)² − mean(x)²

σ(x) is the spread across passes: it differs between molecules and measures how much the network's
prediction depends on which weights are dropped. τ is the model precision, and τ⁻¹ is one constant
added to every molecule's variance. The network does not learn it. The paper relates τ to the prior
length-scale, dropout rate, weight decay and training set size, and the length-scale is itself a
choice, so here τ is fitted after training, as a single scalar that minimises Gaussian NLL on the
screen with the means and spreads held fixed.

**Why NLL includes τ⁻¹.** NLL scores the probability given to the observed value, so it needs the
whole predictive variance. σ² describes only the variation of the network's output, not how far the
true value lies from it. It is 1–13% of the total variance here, so NLL on σ² alone would mainly
report that the intervals are far too narrow.

**Why UCB uses σ only.** UCB is mean(x) + κ·σ(x), where the second term should favour molecules the
model is less sure about. τ⁻¹ is the same for every molecule, so it carries no information about
which to explore. Putting it under the square root, κ·√(σ²(x) + τ⁻¹), with τ⁻¹ the dominant part,
would make the bonus nearly the same everywhere and push the ranking towards the mean alone.

**Table 3.2 — which variance is used where.**
*Purpose:* State in one place which quantity enters each calculation.
*Description:* One row per use.

| use | variance | reason |
|---|---|---|
| UCB score | σ(x) only | only the molecule-dependent part can guide exploration |
| σ-ranks-error criterion (3.4) | σ(x) only | asks what the spread itself orders |
| NLL (3.3, 3.5, 3.8) and calibrated intervals | √(σ²(x) + τ⁻¹) | needs the full predictive variance |
| `gp_total_std` column | √(σ²(x) + τ⁻¹) | total SD, recorded alongside σ |

*Cite:* Gal and Ghahramani (2016), full reference in section 1.2.
*Source:* `MC_DROPOUT_MINIMOL.md` §4; `reports/surrogate_stage2_dropout_grid.md`;
`MINIMOL_UCB_KLADDER_PLAN.md` §6 item 2.
*Takeaway:* κ is defined on σ alone, so a κ value would mean something different on the total SD
and the two must not be mixed. τ does not enter the criterion that chose the dropout rates (3.4).

### 3.3 The grid, and the rule it was first going to be judged by

**Table 3.3 — 4×4 NLL of (MC spread + 1/τ).**
*Purpose:* Give the calibration surface over the grid under the original selection rule.
*Description:* Trunk {0, 0.02, 0.05, 0.1} × head {0.05, 0.1, 0.2, 0.5}, two seeds per cell, 32
models; NLL on the screen, lower better. Winner 0.1/0.5 at 0.9761; chosen cell 0.05/0.2 at 0.9832.
*Source:* `reports/surrogate_stage2_dropout_grid.md`.
*Takeaway:* The whole grid spans 0.055 of NLL and the trunk-0 row is clearly worst, so dropout in
the trunk helps. The winner sits in a corner of the grid, so its optimum may lie outside it, and
its two seeds differ by 0.0060 — as large as its lead.

### 3.4 Why lowest NLL was dropped, and what replaced it

**Table 3.4 — 4×4 Spearman of σ against |error| at matched μ.**
*Purpose:* Score the grid on the property κ actually depends on: does the spread rank errors among
molecules the model scores alike?
*Description:* The screen split into 50 equal groups by predicted mean; within each, Spearman of
the MC spread against absolute error; averaged over groups then seeds. Best 0.02/0.1 at 0.113;
chosen 0.05/0.2 at 0.105; trunk-0 row 0.060–0.079.
*Source:* `reports/surrogate_stage2_dropout_grid.md`; `src/analyze_stage2.py`.
*Takeaway:* NLL mostly measures the mean — the NLL winner's lead over its neighbour is 0.0050
while the same comparison with a single constant variance differs by 0.0052 — so it is the wrong
score for choosing a *spread*. Conditioning on μ removes the part of the σ–error correlation that
runs through μ, which is the only way to see what σ adds. The signal is small but it is positive
everywhere except the trunk-0 row.

**Table 3.5 — 4×4 fit (RMSE and Spearman at pProp ≥ 3.5).**
*Purpose:* Bound what the σ-based choice costs in accuracy.
*Description:* RMSE then tail Spearman per cell. Chosen 0.05/0.2: 0.654 / 0.642. Best fit 0.1/0.1:
0.654 / 0.649. Best RMSE 0.1/0.5: 0.650 / 0.647. Trunk-0 row: 0.674–0.682.
*Source:* same report.
*Takeaway:* Selecting on σ cost about 0.004 RMSE and 0.007 tail Spearman against the best-fitting
cell in the grid — inside two-seed noise. The trunk-0 row is the *worst-fitting* row, so dropout
here is a regulariser that improves the mean rather than a tax paid for uncertainty. This is the
table to point at if anyone asks whether the best-fitting model should have been carried forward
instead.

**Figure 3.1 — `fig1_selection`.**
*Purpose:* Show the two selection surfaces side by side so the judgement is visible.
*Source:* `finetune_minimol/reports/thesis_figures/fig1_selection.{png,pdf}`; captions in the same
directory's `captions.md`; plotted numbers in `numbers.json`.
*Description:* The grid under the σ-ranks-error criterion against the grid under fit, with the
chosen cell marked.
*Takeaway:* 0.05/0.2 is not optimal on either axis and is close to optimal on both. Within the
trunk-0.05 row the head rate moves σ by only 0.003, so 0.2 is not clearly better than 0.05 or 0.1
and was kept partly because stage 1 was tuned at 0.05/0.2. Ranked on the σ criterion alone,
0.02/0.1 would have won, and the report says so.

### 3.5 How much the spread adds beyond the mean

**Table 3.6 — NLL gain over a single constant variance.**
*Purpose:* Put the MC spread against the strongest cheap alternative — a lookup table on μ.
*Description:* Three variance sources on held-out halves of the screen: MC spread + 1/τ (gain
0.001–0.013); μ only, 20 equal groups (0.030–0.037); μ groups each split into five by σ
(0.037–0.050).
*Source:* `reports/surrogate_stage2_dropout_grid.md`; `src/analyze_stage2.py`
(`gain_mc` 0.01099, `gain_mu_bins` 0.03236, `gain_mu_sigma_bins` 0.04583 in
`reports/thesis_figures/numbers.json`).
*Takeaway:* Knowing the prediction is worth three times more than knowing the dropout spread, and
the fair contest is the third row against the second: σ adds 0.002–0.016 beyond μ. Real, small,
and the number to quote whenever this chapter claims the spread carries information. The first two
rows are not an equal contest, since the lookup table learns 20 values while MC dropout fits only τ.

**Figures 3.2–3.3 — `fig3_beyond_mean`, `fig2_usefulness`.**
*Purpose:* Show the same two claims graphically: what σ adds, and that it ranks errors.
*Source:* `reports/thesis_figures/fig3_beyond_mean.{png,pdf}`, `fig2_usefulness.{png,pdf}`.
*Description:* The NLL-gain decomposition, and error against σ in fifths at matched μ.
*Takeaway:* The σ signal survives conditioning on μ but is a gentle gradient, not a separation.
Any acquisition relying on it is relying on a weak ordering, which sets the prior expectation for
sections 4 and 7.

### 3.6 Where the σ ranking works, and a control for it

**Figures 3.4–3.6 — `figA1_across_range`, `figA2_true_bin_control`, `within_mu_rank` summary.**
*Purpose:* Locate the σ signal along the prediction range and rule out the obvious artifact.
*Source:* `reports/thesis_figures/figA1_across_range.{png,pdf}`,
`figA2_true_bin_control.{png,pdf}`, `reports/within_mu_rank/pprop/summary.png` (+ `trunk*.png`),
`reports/within_bin_rank/` (pProp) and `within_bin_rank_y/` (y).
*Description:* The within-group correlation as a function of predicted mean; the same analysis
binned on the *true* score instead of the prediction; and the 50-group average per trunk rate with
seeds as points.
*Takeaway:* Binning on the true score is the wrong control and the appendix figure says why — it
conditions on information the acquisition does not have. The signal is not uniform along the
range, which matters because the GFlowNet samples a narrow high-prediction band, exactly where
there is least headroom.

### 3.7 Passes and cost

**Table 3.7 — T = 50 against T = 100, and the scoring speed-up.**
*Purpose:* Justify using fewer passes during training than for the final selection, and record
what made MC scoring affordable at all.
*Description:* NLL differs by at most 0.0010 and σ's rank correlation is 0.94–0.98 between T = 50
and T = 100; top-1% overlap 92–98% on the prior set (98% at κ = 0) and 96% / 73–75% on the screen
at κ = 0 / above 0, against 45–51% between two independent sets of 50 passes. Then the 10-copies
benchmark: 342 molecules/s against 68 for the naive loop, 5.0× at batch 64 and T = 50.
*Source:* design doc L321–348; `reports/mc_batch_bench/bench_n1024_B64_T50.csv`.
*Takeaway:* T = 50 for the training reward and T = 100 for choosing which molecules to dock. The
50-vs-100 overlap flatters itself because the 50 are half of the 100, and the independent-draws
comparison is the honest bound. Without the copies trick a full ladder arm would not have fitted
in a 3-hour allocation.

### 3.8 The in-vitro check, which is the chapter's main counter-evidence

**Table 3.8 — in-vitro NLL under three variance choices.**
*Purpose:* Test the spread on the one set that is a genuine distribution shift.
*Description:* NLL with the screen's τ (2.6–3.2); with τ refitted in vitro; and with a single
constant variance — the last two equal to within 0.002.
*Source:* `reports/surrogate_stage2_dropout_grid.md` "Checks";
`outputs/surrogate_pprop_v1/stage2_v1/_analysis/per_model.csv`
(`nll_invitro_refit`, `nll_invitro_constant`).
*Takeaway:* Under real distribution shift the dropout spread carried essentially no information
beyond a constant, and the screen's τ is far too small there. This is the property an
active-learning loop depends on, since every round queries chemistry the surrogate has not seen.
It is one set of 1,521 molecules, so it is a warning rather than a refutation — and an earlier
reading that the spread was *worse* than constant compared unlike baselines and was wrong.

**Conclusion.** Dropout rates are trunk 0.05 / head 0.2, chosen on how well σ ranks errors among
molecules with similar predictions rather than on NLL, at a cost of about 0.004 RMSE against the
best-fitting cell. The spread carries real but weak information — 0.002–0.016 NLL beyond a
μ-lookup table — and carries none on the in-vitro set. Those two numbers, one positive and one
null, frame every κ result that follows.

---

## 4. Choosing κ on labels: the replay experiments

**Purpose.** Check that an uncertainty bonus changes which molecules the reward ranks highest, then
settle whether it finds more hits, using ground truth and a full retrain between rounds.

### 4.1 Does κ change the ranking?

**Table 4.1 — overlap of each κ's top picks with κ = 0 (`y` scale).**
*Purpose:* A sanity check that adding κ·σ gives higher reward to different molecules, namely ones
the network is less certain about. Exploration itself is left to the GFlowNet.
*Description:* The labelled screen ranked by the `y`-scale UCB; fraction of the κ = 0 top N that
stays in the top N, and the mean σ of the picks. Mean of two seeds.

| κ | 0 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| overlap, top 10k | 100% | 96.8% | 89.6% | 73.4% | 46.8% | 23.9% |
| overlap, top 25k | 100% | 95.8% | 90.0% | 83.3% | 76.2% | 61.9% |
| mean σ of top 10k | 0.0358 | 0.0363 | 0.0379 | 0.0417 | 0.0465 | 0.0489 |

*Source:* `finetune_minimol/reports/kappa_replay/round1_sweep.csv`; `src/kappa_round1_sweep.py`.
*Takeaway:* κ does change the ranking, and in the intended direction: the picks' mean σ rises with
κ. The change is small up to κ = 5 and large from κ = 20. The reward increases with the UCB score,
so apart from ties at the floor this is also the change in reward ranking. Whether the change finds
more hits is section 4.2.

### 4.2 Three rounds, with the surrogate refit each round

**Table 4.2 — cumulative hits after rounds 1, 2 and 3.**
*Purpose:* Answer the one question a static sweep cannot: does exploring teach the model enough to
catch up?
*Description:* κ ∈ {0, 5, 10, 20, 50}, two seeds, 10,000 picks per round from the 230,887-molecule
screen with true labels standing in for docking; the surrogate refit from scratch each round on the
300k set plus all picks so far under the stage-2 recipe. Round-3 cumulative hits, mean of two
seeds: 14,529 (κ 0), 14,487 (κ 5), 14,332 (κ 10), 13,424 (κ 20), 7,758 (κ 50).
*Source:* `finetune_minimol/outputs/kappa_replay/kappa*/seed*/round*/metrics.json`;
`src/kappa_replay.py`, jobs 12009144 and 12009145; results table in design doc L296–304.
*Takeaway:* No κ above 0 caught up by round 3, and the ordering is the same as after round 1 — the
cost of exploring was never repaid. The two seeds agree at every κ (κ 0: 14,536 and 14,522), so
this is not a seed artifact. This is the chapter's strongest κ evidence because it is the only
experiment in which the surrogate actually learns from what was picked.

**Figure 4.1 — cumulative hits against round, one line per κ.**
*Purpose:* Show that the gap does not close, which a three-column table states but does not
display.
*Source:*
`minimol_ucb_chapter/5_2_three_round_replay/replay_cumulative_hits.png`, drawn by
`plot_replay_hits.py` over `finetune_minimol/outputs/kappa_replay/*/seed*/round*/metrics.json`.
Both seeds are drawn faintly behind each mean, with the random-picking line (683 hits per round)
and the pool's total (15,767) for reference.
*Takeaway:* The curves run parallel from round 1 rather than converging — if exploring were paying
back, the κ > 0 curves would steepen in rounds 2–3, and none does. κ = 5 and 10 track κ = 0
closely (−0.3%, −1.4% at round 3) while κ = 20 and 50 never recover (−7.6%, −46.6%). The two
seeds lie almost on top of each other at every κ, so the ordering is not seed noise.

### 4.3 How much of the score is the uncertainty term

**Table 4.3 — share of the UCB score contributed by κ·SD.**
*Purpose:* Explain why a large weight changes the ranking so little.
*Description:* Mean per-molecule share for κ = 5, 10, 50 on four populations: the whole validation
screen, its enriched subset, the whole prior set, and the prior's enriched subset.
*Source:* design doc L306–320.
*Takeaway:* At κ = 10 the bonus is 70% of the score on the full screen yet reorders only 27% of
the top 10k, because SD rises with the mean and a term that tracks the mean is nearly a rescaling.
The share is consistently lower on the enriched subsets (52% against 70% at κ = 10), so the bonus
is *least* influential exactly where the hits are.

### 4.4 What the replay cannot test

**Table 4.4 — limitation / why it matters.**
*Purpose:* Bound the conclusion before it is used, since the replay is a proxy for the real loop.
*Description:* Five rows — selection only, so κ never affects the reward the policy trains on; a
fixed labelled pool rather than GFlowNet output; 10k batches against the planned 25–50k; each
round adds only 3% to the training set; refit models see their own picks, so accuracy-over-rounds
figures must exclude them.
*Source:* design doc L283–295.
*Takeaway:* The replay tests κ as a *selection* rule under retraining, not κ as a reward shape.
Its pool holds 15,767 hits in 230,887 molecules, far richer than the 1.7B library's ~17,000, so
greedy has unusually little to miss. A κ rejected at 10k picks could still be acceptable at 25–50k.

**Conclusion.** With ground truth and a full refit between rounds, κ = 0 found the most hits and no
larger κ closed the gap by round 3. The four real limits are that this is y-scale UCB (section 5
shows why that matters), that the grid starts at κ = 5 and never tested the value section 7 later
selects, that the pool is a fixed and unusually hit-rich labelled set, and that κ affected
selection only. It is nonetheless the only multi-round κ evidence in the chapter.

---

## 5. The y-scale K ladder, and the defect it exposed

**Purpose.** Report the first full GFlowNet ladder, show that κ did nothing in it, and
establish that the cause was the scale on which the UCB was formed rather than κ itself.

### 5.1 Sixteen arms, and only one axis moved

**Table 5.1 — validity at the end of training, κ × K.**
*Purpose:* Give the generative cost of K and show that κ is not the axis that moves it.
*Description:* κ {0, 5, 10, 50} × K {30, 100, 300, 1000}, seed 42, desalted, 5,000 steps,
100,000-molecule pool, stub oracle. Validity = valid/generated pooled over training steps
4,901–5,000.

| κ | K = 30 | K = 100 | K = 300 | K = 1000 |
|---|---|---|---|---|
| 0 | 0.961 | 0.918 | 0.797 | 0.461 |
| 5 | 0.958 | 0.891 | 0.835 | 0.711 |
| 10 | 0.958 | 0.902 | 0.805 | 0.676 |
| 50 | 0.961 | 0.909 | 0.835 | 0.706 |

*Source:* `outputs/ampc/k_ladder_minimol/kladder_minimol-ucb*-desalt_K*_s42_steps5000/
training_steps_round_0001.csv`; job 12034832 ran the K = 1000 rung, four arms on one H100 node in
1:20:42.
*Takeaway:* Validity falls with K at every κ and is flat across κ at every K except K = 1000,
where κ = 0 collapses to 0.461 while the three κ > 0 arms sit at 0.68–0.71 — a single-seed
outlier, not a trend, since it is non-monotone in κ. **Note the definition:** section 8 of
`MINIMOL_UCB_KLADDER_PLAN.md` quotes whole-run averages instead (0.956/0.887/0.837/0.716 for the
pProp κ = 0 arms, against 0.954/0.863/0.802/0.641 over the last 100 steps), and the end-of-training
value is the one that describes generation.

**Figures 5.1–5.8 — the eight ladder panels.**
*Purpose:* Show the K trade-off, what K does to the reward, and that κ changes none of it.
*Source:* `thesis/sf_activelearning/minimol_ucb_chapter/6_1_y_scale_sixteen_arms/` —
`validity_at_5k_vs_K.png`, `synthesizability_at_5k_vs_K.png`, `duplicate_rate_vs_K.png`,
`reward_vs_K.png`, `pool_posterior_vs_K.png`, `marginal_accept_vs_pool_fill.png`,
`pool_max_sim_violin.png`, `pool_median_sim_violin.png`. Drawn by the eight scripts in
`4_1_beta_tuning_minimol/` with `MINIMOL_FIG_OUT` set; see that folder's `README.md`.
*Description:* Validity and synthesizability at the end of training against K; duplicate rate of
the final generation; the log-score distribution during training; pool mean and SD against the
scored prior sample; marginal acceptance as the pool fills; and within-pool Tanimoto violins.
*Takeaway:* The four κ curves lie on top of each other at every K on every panel, with one
exception — κ = 0 at K = 1000 drops to 0.461 validity against 0.68–0.71 for κ > 0 — and that
exception is non-monotone in κ, so it reads as a single-seed arm rather than an effect.
Synthesizability moves the *opposite* way to validity (0.937 → 0.956–0.966 as K rises), because it
is measured among *valid* molecules: K makes the policy fail the validity filter more often while
the molecules that survive are no harder to make. The duplicate rate stays at 1–4e-4 and marginal
acceptance is flat as the pool fills, so nothing here is mode collapse.

**Table 5.1b — a note the figures make visible: κ = 0 at K = 1000.**
*Purpose:* Flag the one arm that does not fit the pattern, before it is read as a κ effect.
*Description:* Validity 0.461 and 203,648 attempts to fill the pool, against 133,760–139,264 for
κ 5/10/50 at the same K.
*Takeaway:* It still filled its pool inside the 500,000-attempt cap, so it is a healthy arm with a
poor validity rate, not a failure. Because the same comparison on the pProp scale shows κ = 0 at
0.641 and κ = 2 at 0.693 — a 5-point gap, not a 24-point one — the y-scale gap is most likely
seed noise amplified by a steep β. A seed-43 replicate at K = 1000 would settle it.

### 5.2 Why κ could not matter on the `y` scale

**Table 5.2 — the mean–SD relationship on both scales, same passes.**
*Purpose:* Identify the mechanism: on `y`, `mean + κ·SD` is almost a rescaling of the mean.
*Description:* On the 83,811-molecule prior set, from `prior/prior_samples_T100.npy` and the same
passes inverted through `g`:

| | y scale | pProp scale |
|---|---|---|
| corr(mean, SD) | 0.942 | 0.814 |
| R² of log SD on log mean | **0.977** | 0.524 |
| SD/mean, median | 0.402 | 0.136 |
| screen, all: R² of log SD on log mean | 0.969 | 0.743 |
| screen, true pProp ≥ 3.5: R² of log SD on log mean | 0.542 | 0.071 |

The last two rows repeat the analysis on the labelled screen (230,887 molecules; 30,887 at true
pProp ≥ 3.5), mean of two seeds.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §7.1; screen rows from
`minimol_ucb_chapter/6_2_why_kappa_could_not_matter/sd_vs_mean_screen.py` and the CSV beside it.
*Takeaway:* The surrogate mapped every pass through `g` and took moments on `y`; `g` is steeply
convex where the data sits, so by the delta method `SD_y = g'(pProp)·SD_pProp`, and with `g' ∝ y`
there, `SD_y ∝ y`. 98% of the log-variance of the SD is then the prediction itself, making
`mean + κ·SD ≈ mean·(1 + 0.4κ)` — a monotone rescaling that the per-κ β recalibration absorbs
exactly. Spearman against the pure-mean ranking was 0.996 / 0.993 / 0.990 at κ = 5 / 10 / 50,
which is why 16 arms differed only in K. R² is the share of the differences in σ between
molecules (on a log scale) that the mean predicts, so the share it does not predict rises from
about 2% on `y` to 48% on pProp on the prior set, and from about 3% to 26% on the whole screen.
Among screen molecules at pProp ≥ 3.5 the SD is much less tied to the mean on both scales,
though restricting the range tends to lower R² by itself.

**Figure 5.3 — SD against mean, on `y` and on pProp.**
*Purpose:* Make the degeneracy visible in one panel pair.
*Source:*
`minimol_ucb_chapter/6_2_why_kappa_could_not_matter/sd_vs_mean_both_scales.png`, drawn by
`plot_sd_vs_mean.py` over both prior pass files — the *same* 100 passes over the same 83,811
molecules on each panel.
*Description:* Log–log hexbin of SD against mean, with the fitted line of log SD on log mean and
its R², plus corr(mean, SD) and the median SD/mean.
*Takeaway:* The `y` panel is a line (R² 0.977, slope 0.80) and the pProp panel is a cloud
(R² 0.524, slope 0.36) — the figure *is* the argument of table 5.2. Median SD/mean falls from
0.401 to 0.136, so the uncertainty term stops being a fixed 40% surcharge on the prediction and
becomes something that varies between molecules. This is the single panel to show anyone who asks
why the acquisition was rebuilt.

### 5.3 Two claims retracted in the course of this analysis

**Table 5.3 — claim / what was measured / verdict.**
*Purpose:* Record two wrong explanations, both of which were plausible and both of which
measurement killed.
*Description:* (i) "The y-scale mean already carries a hidden uncertainty bonus by Jensen":
measured `E[g(pProp)]/g(E[pProp])` is 1.056 at the median (p99 1.54), leaves the ranking untouched
(Spearman 0.99991, top-1% overlap 0.993) and is *negatively* correlated with `SD_pProp` (−0.17).
(ii) "κ is inert": too strong — y-scale κ = 50 moved the top 1% by 25%.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §7.1.
*Takeaway:* The κ = 0 arms were genuinely greedy, so the ladder's κ = 0 column is a clean control
rather than a weak-UCB arm. And κ does reorder at large values — it just reorders without
improving, which is the distinction section 7 then measures against labels. The correct statement
is that the y-scale κ axis was *confounded*, not that uncertainty is useless.

**Conclusion.** Sixteen arms showed a strong K effect and no κ effect, and the cause was
diagnosable: forming the UCB after mapping each pass through a steeply convex `g` makes the SD
proportional to the mean, so κ became a rescaling β undoes. This invalidates the ladder as
evidence about κ while leaving it valid as evidence about K. The response was to rebuild the
acquisition on the pProp scale and re-run everything there rather than to infer across scales.

---

## 6. Rebuilding the UCB on the pProp scale

**Purpose.** State the one-line change, and show it was verified rather than assumed — this is
the methods section the later results depend on.

### 6.1 The change

**Table 6.1 — the two score definitions.**
*Purpose:* Pin the difference precisely, since the two agree at κ = 0 to Spearman 0.99991 and
differ in exactly one place.
*Description:* y-scale: `a = mean_t[g(pProp_t)] + κ·SD_t[g(pProp_t)]`. pProp-scale:
`a = g(mean_t[pProp_t] + κ·SD_t[pProp_t])` — moments taken on pProp, mapped through `g` once.
*Source:* `src/activelearning/acquisition/mc_pprop_ucb.py`; the surrogate now caches and saves the
**pProp** passes with `y` derived per pass (`applications/molecules/mc_dropout_minimol.py`).
*Takeaway:* Mapping once keeps the score in hit-rate units, so K means the same thing as for the
GP arms, while the uncertainty is added where it is not proportional to the mean. At κ = 0 the two
differ only by Jensen (1.056 median ratio) and reorder nothing, which is why the κ = 0 arms still
had to be re-run: β and the floor are re-derived from the new column, so the reward differs even
when the ranking does not. On the prior set, the mean explains 98% of the variation in log σ on `y` but 52%
on pProp (97% against 74% on the labelled screen; Table 5.2, Figure 5.3); this does not by itself show that κ finds more hits (section 7).

### 6.2 Verification

**Table 6.2 — the gate checks and their residuals.**
*Purpose:* Show that nothing in this chapter rests on an unchecked numerical step.
*Description:* Version parity between repos (dropout-off pProp within 2.4e-6, MC mean difference
1.1e-7, SD ratio 1.0, identical graphs, same 38 live modules — job 12019203); the surrogate check
(dropout-off within 3e-5, UCB identity exact at κ 0/5/10/50 — job 12019524); the smoke-arm gate
(`exp(score_pprop_ucb_log) = g(mean_pProp + κ·SD_pProp)` to 8e-17 against the saved passes — job
12037527); the prior inversion (y moments reproduced to 1e-16).
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §§3, 5, 7.5; `tests/acquisition/test_mc_pprop_ucb.py`
(12 tests, including that κ = 0 is the mapped mean and not the mean of mapped passes).
*Takeaway:* The pool is scored once and the saved passes reproduce the score column exactly, so
any κ can be recomputed after the fact from files on disk. Two earlier attempts failed because
loading MiniMol reseeds torch and numpy, which the surrogate now undoes — a reproducibility trap
worth stating.

### 6.3 Re-scoring the prior set without a GPU

**Figure 6.1 — `g`'s rising branch with the prior passes overlaid.**
*Purpose:* Justify inverting the saved y-scale passes rather than re-running 100 GPU passes.
*Source:* `minimol_ucb_chapter/7_3_prior_rescoring/invertible_branch.png`, drawn by
`plot_invertible_branch.py` over `scripts/minimol_pprop_ucb_prior.py`'s `rising_branch` and both
prior pass files.
*Description:* The invertible branch pProp ∈ [0, 6.32] with the histogram of all **8,381,100**
prior passes on it; measured range [0.000, 5.552], **0** above the peak and **0** below the floor.
The prior's p99 of the mean, pProp 2.53, is marked.
*Takeaway:* Because `g` is constant for pProp ≤ 0 and turns over at 6.32, inversion is valid only
on that branch — and no prior pass falls outside it, so the inversion is exact rather than
approximate. The script refuses to run otherwise, which is what makes a CPU-only re-scoring
trustworthy.

**Conclusion.** The acquisition now forms `mean + κ·SD` on pProp and maps the result through the
hit-rate model once, which keeps the reward in the units K is defined in. Every numerical step was
checked against the saved passes to between 1e-16 and 3e-5, and the prior set was re-scored on CPU
by exact inversion. Nothing is inherited from the y-scale ladder: β and the floor are re-derived
from the new score column for every arm.

---

## 7. Choosing κ on the pProp scale

**Purpose.** Re-derive κ on the corrected scale, against labels.

### 7.1 κ on the labelled screen

**Table 7.1 — hits at 25k against κ = 0, both thresholds, both seeds.**
*Purpose:* Measure κ where ground truth exists and the molecules are the ones that matter.
*Description:* Rank the 230,887-molecule screen by `mean + κ·SD_pProp`, take the top 25,000, count
true hits; change relative to κ = 0.

| vs κ = 0 | κ 1 | κ 2 | κ 3 | κ 5 | κ 10 |
|---|---|---|---|---|---|
| pProp ≥ 5, seed 0 | +0.42% | +0.77% | **+0.81%** | +0.28% | −2.7% |
| pProp ≥ 5, seed 1 | +0.52% | +0.82% | **+0.89%** | +0.41% | — |
| pProp ≥ 3.5, seed 0 | +0.33% | **+0.52%** | +0.29% | −1.17% | −5.9% |
| pProp ≥ 3.5, seed 1 | +0.44% | **+0.51%** | +0.23% | −1.27% | — |

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §7.3, from
`data/surrogate_v1/pprop/ampc_val_screen_232k_labelled.csv` merged with
`stage2_v1/e7b59f31/seed{0,1}/predictions_screen.csv`.
*Takeaway:* The pProp scale does not rescue κ: the best gain is under 1% and the effect is negative
by κ = 10, which reorders 20% of the top 10k and loses 5.3% of the hits. On the screen the SD is
*more* mean-explained than on the prior set (R² 0.735 against 0.524), so the degeneracy of section
5.2 is reduced but not removed. Among molecules at pProp ≥ 3.5 the mean's own Spearman against
truth is only 0.645, so there is little headroom for a correction term of any kind.

**Table 7.1b — does κ change the reward ranking on pProp?**
*Purpose:* The pProp counterpart of table 4.1.
*Description:* The labelled screen ranked by the reward score `g(mean + κ·σ)`; overlap with the
κ = 0 top N, mean σ of the picks, and the number of molecules whose `mean + κ·σ` passes the peak of
`g` (pProp 6.32). Mean of two seeds.

| κ | 0 | 1 | 2 | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|---|---|
| overlap, top 10k | 100% | 98.5% | 96.9% | 95.1% | 89.8% | 2.2% | 0.0% | 0.0% |
| overlap, top 25k | 100% | 97.8% | 95.4% | 92.8% | 87.7% | 44.8% | 1.2% | 0.0% |
| mean σ of top 10k | 0.227 | 0.228 | 0.230 | 0.232 | 0.237 | 0.260 | 0.193 | 0.106 |
| molecules past the peak | 0 | 0 | 0 | 147 | 3,510 | 18,282 | 93,058 | 166,968 |

*Source:* `minimol_ucb_chapter/7_1_does_kappa_change_ranking/kappa_ranking_pprop.py` and the CSV
beside it.
*Takeaway:* At small κ the ranking changes slightly and towards higher σ; κ = 2 keeps 97% of the
top 10k and puts no screen molecule past the peak. From κ = 3, and heavily by κ = 10, `g` turns
over and gives the most optimistic molecules a *lower* reward, so the large overlap losses there
are mostly this fold and not preference for uncertainty. Table 7.1 and figure 7.1 rank by
`mean + κ·σ` without `g`, so at large κ they do not describe the reward (without `g`, κ = 10 keeps
about 79% of the top 10k).

**Table 7.2 — reproduction of the replay's round 1.**
*Purpose:* Validate the measurement before drawing a conclusion from it.
*Description:* κ = 0 gives 8,838 hits at 10k and 14,037 at 25k here, against 8,767 and 13,948 in
the 2026-12-01 replay — the same measurement through different code.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §7.3; `reports/kappa_replay/round1_sweep.csv`.
*Takeaway:* The two agree to within 0.8% and the base rate matches the replay's "random finds
about 6.8%", so the screen-side κ numbers and the replay's are the same quantity. Any disagreement
between sections 4 and 7 is therefore about scale and κ grid, not about method.

**Figure 7.1 — hits at 25k against κ, both thresholds, both seeds.**
*Purpose:* Show the optimum and how shallow it is.
*Source:* `minimol_ucb_chapter/8_2_kappa_on_the_screen/hits_vs_kappa.png`, drawn by
`plot_hits_vs_kappa.py` over the screen CSV and both seeds' `predictions_screen.csv`. κ is swept
on a finer grid than table 7.1: 0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10.
*Description:* Percentage change in hits at 25k against κ = 0, one panel per hit definition, one
line per seed.
*Takeaway:* The optimum is real, reproducible across seeds, and worth under 1%: the ≥ 5 curve
peaks at κ 2.5–3 (+0.81%, +0.89%) and the ≥ 3.5 curve peaks at κ 2 (+0.52%, +0.51%). Both curves
are flat between κ 1.5 and 3, so the choice inside that range is nearly free, and both have
crossed zero by κ 4–5 and fall steeply after. The two panels peaking in different places is the
threshold dependence table 7.3 quantifies.

### 7.2 The decision, and its threshold dependence

**Table 7.3 — κ = 2 against κ = 3.**
*Purpose:* Record a genuine ambiguity rather than presenting a clean winner.
*Description:* κ = 3 wins at pProp ≥ 5 by 5–10 molecules out of about 14,100 (0.04–0.07%); κ = 2
wins at ≥ 3.5 by about 0.25 points. Both orderings reproduce across the two seeds.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §7.3.
*Takeaway:* The ordering depends on the hit definition reproducibly, so it is a real threshold
dependence and not noise. κ = 2 was taken as the better of the two where the margin is resolvable
and never much worse. If the thesis settles on pProp ≥ 5 as the hit definition, κ = 3 is the
defensible pick instead, and a third arm to separate them was judged not worth the GPU hours.

**Conclusion.** On the corrected scale and against labels, κ ≈ 2–3 is the measured optimum and the
gain is under 1% of hits at 25k, turning negative by κ = 10. κ = 2 was chosen, with the threshold
dependence recorded rather than hidden. K keeps its prior-set calibration; κ is chosen on labels.

---

## 8. The pProp ladder, and where the frontier ends

**Purpose.** Report the eight corrected-scale arms, locate the end of the useful K range, and
show κ is inert at every K in the generative setting as well as the selective one.

### 8.1 Eight arms, by predicted pProp

**Table 8.1 — counts out of each 100,000-molecule pool, T = 100 mean predicted pProp.**
*Purpose:* The chapter's central result table: what each (κ, K) actually generates.
*Description:* Seed 42, desalted, 5,000 steps.

| κ | K | ≥ 3.5 | ≥ 4 | ≥ 4.5 | ≥ 5 | max | median |
|---|---|---|---|---|---|---|---|
| 0 | 30 | 304 | 48 | 16 | 5 | 5.42 | 0.82 |
| 2 | 30 | 299 | 57 | 16 | 4 | 5.40 | 0.82 |
| 0 | 100 | 440 | 95 | 22 | 6 | 5.57 | 0.85 |
| 2 | 100 | 455 | 100 | 26 | 6 | 5.30 | 0.88 |
| 0 | 300 | 632 | 126 | 25 | 5 | 5.41 | 0.90 |
| 2 | 300 | 621 | 132 | 25 | 8 | 5.30 | 0.92 |
| 0 | 1000 | 737 | 191 | 47 | 16 | 5.49 | 0.93 |
| 2 | 1000 | 812 | 187 | 50 | 15 | 5.39 | 0.94 |

*Source:* `outputs/ampc/k_ladder_minimol_pprop/kladder_minimol-pprop-ucb{0,2}-desalt_K*_s42_steps5000/
pool_pprop_samples_round_0001.npy`; jobs 12037795, 12037796, 12042085.
*Takeaway:* K moves every column — ≥ 4 rises from 48 to 191 between K = 30 and K = 1000, a factor
of four — while κ moves none of them beyond Poisson noise (±14 at n ≈ 190, ±4 at n ≈ 15). The
policy reaches where the prior never does: the prior set has 62 molecules at ≥ 3.5 and **zero** at
≥ 5 out of 83,811, so ≥ 3.5 is enriched about tenfold at K = 1000. Lean on the ≥ 4 column; the
≥ 5 counts are too small to resolve.

### 8.2 What K costs

**Table 8.2 — generation health by arm.**
*Purpose:* Price the counts in section 8.1 in validity, yield and attempts.
*Description:* Validity over training steps 4,901–5,000; generation yield, duplicate rate and
attempts to fill 100,000.

| κ | K | validity | yield | duplicate rate | attempts |
|---|---|---|---|---|---|
| 0 | 30 | 0.954 | 0.962 | 2.5e-04 | 103,936 |
| 0 | 100 | 0.863 | 0.878 | 2.3e-04 | 113,920 |
| 0 | 300 | 0.802 | 0.830 | 2.2e-04 | 120,448 |
| 0 | 1000 | 0.641 | 0.702 | 2.2e-04 | 142,464 |
| 2 | 30 | 0.954 | 0.966 | 2.8e-04 | 103,552 |
| 2 | 100 | 0.913 | 0.933 | 3.0e-04 | 107,136 |
| 2 | 300 | 0.829 | 0.853 | 3.1e-04 | 117,248 |
| 2 | 1000 | 0.693 | 0.755 | 1.9e-04 | 132,480 |

*Source:* the arms' `training_steps_round_0001.csv` and `generation_summary_round_0001.json`.
*Takeaway:* Validity falls from 0.95 to 0.64 across the ladder while the duplicate rate stays at
about 2e-4, so the policy is not collapsing onto a few molecules — it is producing chemistry that
fails the filters. Every arm still filled its pool well inside the 500,000-attempt cap. One
unexpected consistency: κ = 2 holds 3–5 points more validity than κ = 0 at every K above 30, so
the uncertainty term is mildly *beneficial* generatively even though it moves no count — most
likely through a slightly flatter reward after β recalibration.

**Figures 8.1–8.8 — the eight ladder panels, pProp scale.**
*Purpose:* Show the K trade-off, pool-filling behaviour and within-pool diversity on the scale the
chapter carries forward.
*Source:* `thesis/sf_activelearning/minimol_ucb_chapter/9_2_pprop_what_K_costs/` — the same eight
filenames as section 5.1, drawn by `4_1_beta_tuning_minimol_pprop/` with `MINIMOL_FIG_OUT` set.
*Description:* As in 5.1, with two κ instead of four. The marginal-acceptance panel parses the
Slurm log copied into each arm folder.
*Takeaway:* Marginal acceptance is **flat across the whole pool fill** at every K (K = 1000:
0.704 at 25k accepted, 0.693 at 50k, 0.695 at 75k), so the policy is not depleting a finite set of
acceptable molecules — which is the empirical support for section 8.4's claim that a 300,000-molecule
pool yields about three times as many molecules at ≥ 4 rather than hitting diminishing returns.
Within-pool similarity rises only slightly with K (median maximum Tanimoto 0.475 → 0.488–0.490,
median pairwise 0.126 → 0.130), so the policy is concentrating gently rather than collapsing. κ = 2
sits above κ = 0 on validity and acceptance at every K above 30 and is indistinguishable
everywhere else.

**Table 8.2b — diversity of the molecules that matter.**
*Purpose:* Check concentration where it would do harm — among the high-prediction molecules a dock
set would be drawn from — rather than over the whole pool.
*Description:* The predicted-≥ 4 subset only, Morgan r = 2 / 2048 bits: median pairwise Tanimoto
0.189 → 0.176 and median nearest-neighbour 0.387 → 0.477 from K = 30 to K = 1000, with the
fraction above 0.7 rising from 0.0% to 2.1%.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8.
*Takeaway:* The nearest-neighbour similarity rises while the pairwise median falls, so the subset
is forming small neighbourhoods inside a still-diverse set rather than converging on one scaffold.
At 2.1% above 0.7 the count gain from K is new chemistry, not near-duplicates. This is the table to
cite when claiming the K = 1000 pool is usable as a dock set.

### 8.3 The ceiling belongs to the surrogate, not to K

**Table 8.3 — maximum prediction per arm against the surrogate's own ceiling.**
*Purpose:* Explain why a larger K cannot buy better molecules, only more of the same quality.
*Description:* Maximum T = 100 mean predicted pProp per arm (5.42, 5.57, 5.41, 5.49 at κ = 0;
5.40, 5.30, 5.30, 5.39 at κ = 2) against the model's maximum prediction over the whole
230,887-molecule screen (5.87) and the screen's true maximum (9.23); plus the stage-1 finding that
every sweep run underpredicts hits by 0.52–1.13 pProp.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8; `reports/surrogate_stage1_sweep_6b17tucr.md`.
*Takeaway:* The maximum is flat across the entire ladder and sits below what the surrogate will
predict for any molecule it has ever seen, so the ceiling is the regression's tail compression
rather than the policy's reach. More K cannot break it; only a better surrogate can. This is the
single most important limitation on the whole programme and connects directly back to section 2.4.

### 8.4 Scale the pool, not K

**Table 8.4 — 300,000-molecule pool against K = 3000.**
*Purpose:* Show that the one thing K buys is available more cheaply.
*Description:* The ≥ 4 rate is a property of the trained policy (0.19% at K = 1000, duplicate rate
2e-4), so a 300k pool at K = 1000 yields about 570 molecules at ≥ 4 at validity 0.70, against
perhaps 250–300 at validity ~0.60 for K = 3000 at 100k. Costs: generation and T = 100 scoring scale
linearly (~35 min of scoring instead of ~11), and at yield 0.70 a 300k pool needs ~430k attempts,
so `max_generation_attempts` must rise above its current 500,000.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8.
*Takeaway:* Raising `sampler.n_samples` needs no retraining, since the policy is fixed by the time
generation starts. Validity was *not* the reason to stop the ladder — the decline per decade is
−0.13, −0.10, then −0.23, extrapolating to about 0.60 at K = 3000, which is survivable. K was
stopped because it buys count and not quality, and count is cheaper from pool size.

### 8.5 κ is inert generatively, not only selectively

**Figures 8.5–8.6 — survival curves of predicted pProp.**
*Purpose:* Show the two κ produce the same distribution, not merely the same thresholded counts —
a threshold is one point on a curve and could hide a difference either side of it.
*Source:* `minimol_ucb_chapter/9_5_kappa_inert_generatively/survival_curves_by_K.png` (four
panels, one per K) and `survival_curves_all_arms.png` (all eight on one axis, line weight for K
and colour for κ), drawn by `plot_survival_curves.py` over the arms' pool passes.
*Description:* Molecules above a predicted-pProp cut against the cut, log count axis, cut from
3.0 to 5.6.
*Takeaway:* The two κ curves lie on top of each other across the whole range at every K, so κ's
null is a statement about the distribution and not an artifact of where the threshold was put.
The four K curves are cleanly separated and roughly parallel, so K shifts the whole upper tail
rather than stretching it — consistent with K buying count and not quality (8.3). The purpose of
these two arms (plan md §7.4) was to detect an interaction that a static selection experiment
cannot see — that β amplifies log-score differences, so a reordering inert
under a flat reward might not be under a steep one. No such interaction appeared at any of the
four temperatures.

**Conclusion.** K = 1000 is the best of the four rungs tested and is good enough rather than
optimal: it fills a 100k pool at 0.64 validity inside the attempt cap, enriches ≥ 3.5 about
tenfold over the prior, and yields 191 molecules at predicted ≥ 4 whose diversity is healthy. κ = 2
changes nothing at any K, so the κ question is closed on the generative side as well as the
selective one. The ladder stops here because the quality ceiling is the surrogate's, and the count
that K buys is cheaper from a larger pool.

---

## 9. Does the MC sampling need to be at inference at all?

**Purpose.** If only the mean reaches the reward, ask whether 100 stochastic passes beat one
deterministic forward — a question that only arises once κ = 0 is defensible.

### 9.1 How many passes the ranking needs

**Table 9.1 — mean over the first T passes against the T = 100 mean.**
*Purpose:* Separate "fewer passes" from "no dropout", which are different proposals.
*Description:* κ = 0, K = 1000 pool, n = 100,000, median single-pass SD 0.112.

| T | ρ vs T=100 | top-1k overlap | RMSE vs mean | n ≥ 4 |
|---|---|---|---|---|
| 1 | 0.966 | 74.5% | 0.145 | 250 |
| 2 | 0.982 | 80.6% | 0.102 | 217 |
| 5 | 0.993 | 88.0% | 0.064 | 198 |
| 10 | 0.997 | 91.2% | 0.044 | 191 |
| 25 | 0.999 | 95.0% | 0.025 | 189 |
| 50 | 1.000 | 97.2% | 0.015 | 192 |

*Source:* computed from
`outputs/ampc/k_ladder_minimol_pprop/kladder_minimol-pprop-ucb0-desalt_K1000_s42_steps5000/
pool_pprop_samples_round_0001.npy`.
*Takeaway:* A single *stochastic* pass is not free: it loses a quarter of the top 1,000 and
inflates the count at ≥ 4 from 191 to 250, manufacturing tail molecules out of pass noise — a
winner's curse on a noisy estimate. At K = 1000, β multiplies the log score before exponentiation,
so per-pass noise is amplified in the reward rather than averaged out. T = 10 recovers 91% of the
top 1,000 for a tenth of the cost, so if dropout is kept at inference the pass count can fall a
long way.

### 9.2 One deterministic pass against the T = 100 mean

**Table 9.2 — three scorers on the labelled screen, mean of both surrogate seeds.**
*Purpose:* Test the only cheap option that carries no noise: dropout off, one forward.
*Description:* `mc100` = mean of the stored 100 passes, `mc1` = one stored pass, `det` = one
forward with the model in `eval()`. Screen n = 230,887, of which 30,887 at pProp ≥ 3.5.

| scorer | RMSE all | RMSE ≥3.5 | R² all | R² ≥3.5 | ρ ≥3.5 | true ≥5 in top 25k |
|---|---|---|---|---|---|---|
| mc100 | 0.6539 | 1.1525 | 0.7941 | −1.3389 | 0.6424 | 14,006 |
| det | 0.6587 | 1.0241 | 0.7910 | −0.8470 | 0.6470 | 14,036 |
| mc1 | 0.6792 | — | — | — | 0.6213 | 13,752 |

Agreement with `mc100`: `det` ρ = 0.998 and top-1k overlap 0.87; `mc1` ρ = 0.985 and overlap 0.59.
Throughput: 12,600 molecules/s for `det` against about 126 effective for T = 100.
*Source:* `finetune_minimol/reports/deterministic_vs_mc/summary.csv`;
`src/deterministic_vs_mc.py`, `scripts/deterministic_vs_mc.sbatch`, job 12042383 (17:32 on an L40S).
*Takeaway:* The deterministic pass matches the T = 100 mean where it matters and is marginally
*better* against ground truth on both seeds — tail Spearman +0.005 and about +30 more true hits in
a 25,000-molecule dock set — at a hundredth of the cost. The negative R² in the tail is both
scorers underpredicting the top against a small within-subset variance; `det`'s upward warp reduces
it. `mc1` is the clear loser and was never a candidate.

### 9.3 It is a warp, not an offset

**Table 9.3 — mean (`det` − `mc100`) by prediction band, with the MC SD.**
*Purpose:* Show the disagreement is level-dependent, which determines what does and does not
transfer.
*Description:* Seed 0, screen.

| mc100 band | n | mean det − mc100 | mean SD_mc |
|---|---|---|---|
| < 1 | 69,454 | −0.068 | 0.093 |
| 1–2 | 38,649 | +0.030 | 0.171 |
| 2–3 | 72,395 | +0.124 | 0.206 |
| 3–4 | 33,729 | +0.223 | 0.217 |
| 4–4.5 | 5,529 | +0.311 | 0.232 |
| 4.5–5 | 5,520 | +0.369 | 0.236 |
| 5–5.5 | 4,710 | +0.391 | 0.223 |
| > 5.5 | 901 | +0.401 | 0.207 |

Nesting at the 5.0 cut: predicted ≥ 5 goes 5,611 → 9,850, with 4,239 molecules only-`det` and
**0** only-`mc100`.
*Source:* computed from `stage2_v1/e7b59f31/seed0/samples_screen.npy` and
`reports/deterministic_vs_mc/det_e7b59f31_seed0.npy`.
*Takeaway:* `det` reads 0.4 pProp higher at the top and slightly lower at the bottom, and the size
of the shift tracks the MC SD — consistent with each thinned sub-network being a weaker model that
shrinks extreme predictions, a shrinkage that averaging does not undo while the full network
reaches the top freely. Perfect nesting at the threshold is the signature of a monotone warp rather
than a reordering. That is why the rankings agree at ρ = 0.998 while the threshold counts differ by
75%.

**Figure 9.1 — `det` against `mc100`, and the band-bias curve.**
*Purpose:* Show agreement and warp side by side, since the chapter's claim is that the two hold
simultaneously.
*Source:* `minimol_ucb_chapter/10_3_warp_not_offset/det_vs_mc100.png`, drawn by
`plot_det_vs_mc.py` over `stage2_v1/e7b59f31/seed0/samples_screen.npy` and
`reports/deterministic_vs_mc/det_e7b59f31_seed0.npy`.
*Description:* Left, a log-density hexbin of `det` against `mc100` with the identity line, the
pProp 5 cut on both axes and the nesting counts. Right, the mean shift per band with the mean MC
SD on a second axis.
*Takeaway:* The hexbin sits on the identity line at the bottom and lifts steadily above it toward
the top, which is what a warp looks like and what an offset does not. The two curves on the right
rise together up to about pProp 4.5, then the MC SD turns over while the shift keeps climbing —
so the shift tracks the spread but is not simply proportional to it. The nesting at the 5 cut
(4,239 only-`det`, 0 only-`mc100`) is visible as an empty quadrant.

### 9.4 What the literature says about averaging dropout passes

**Table 9.4 — claim / source / what it implies here.**
*Purpose:* Place the measurement in the existing theory, since this is a known question.
*Description:* Four rows — the dropout-off pass computes the normalised weighted *geometric* mean
of the thinned sub-networks, exactly for linear and sigmoid units and approximately in deep nets
(Baldi & Sadowski, NIPS 2013); T-pass averaging is the arithmetic mean and the unbiased MC estimate
of the variational predictive mean under a Bernoulli approximate posterior, which is the Bayes
point estimate under squared loss (Gal & Ghahramani, ICML 2016); weight scaling is nevertheless an
empirically close surrogate for the exact ensemble (Warde-Farley et al., arXiv 1312.6197;
Srivastava's thesis, "Monte-Carlo model averaging vs. weight scaling"); and the MC-dropout
*variance* does not shrink with more data (Osband 2016; Hron et al., ICML 2018).
*Takeaway:* The two scorers estimate genuinely different quantities, so a systematic difference
between them is expected rather than a bug, and the arithmetic mean is the principled one. But the
empirical literature does not say MC averaging wins, and this chapter's measurement is the same
finding on this surrogate. The last row matters only for κ: it is a criticism of the spread, not of
the mean, and at κ = 0 the chapter relies only on the mean.

### 9.5 What switching scorer invalidates

**Table 9.5 — quantity / why it does not transfer.**
*Purpose:* Prevent the two scorers' numbers from being mixed.
*Description:* Threshold counts (every "predicted ≥ 4 / ≥ 5" number in sections 7 and 8 is an
`mc100` number); β and the floor, since the warp changes the *shape* of the log-score distribution
and not only its location; and therefore the meaning of a given K.
*Takeaway:* K = 1000 under `det` is not the same reward landscape as K = 1000 under `mc100`, so β
must be re-derived on the prior set per scorer before the two can be compared. Rankings transfer at
ρ = 0.998; absolute scores do not.

**Conclusion.** One deterministic forward pass reproduces the T = 100 mean's ordering at ρ = 0.998
and is marginally better against ground truth, at a hundredth of the inference cost — so if only
the mean reaches the reward, MC sampling is not needed at inference. It is a monotone warp rather
than a constant offset, which invalidates every threshold count and the β calibration across the
change but not the ranking. Dropout does not leave the method: it remains a training-time
regulariser that improves the mean.

---

## 10. What is carried forward to active learning

**Purpose.** State the three arms taken into the multi-round experiments and the reasoning that
makes each comparison interpretable.

### 10.1 Three arms, because two would be confounded

**Table 10.1 — the arms and what each adjacent comparison answers.**
*Purpose:* Show why the obvious two-arm design cannot attribute its own result.
*Description:*

| arm | inference | κ | what the comparison answers |
|---|---|---|---|
| A | MC, T = 50 | 2 | treatment |
| B | MC, T = 50 | 0 | **A vs B: does the SD help?** Same estimator, bonus removed |
| C | deterministic, one pass, dropout off | 0 | **B vs C: is MC averaging worth 50×?** Production candidate |

Same K = 1000, same seeds, everything else fixed; **β re-derived per arm** — per κ as always, and
now per estimator too (section 9.5). Report hits per round.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §9.3.
*Takeaway:* κ = 2 with MC against κ = 0 deterministic differs in two ways at once — the bonus and
the mean estimator — so a difference between them could not be attributed. Arm B costs one extra
run and makes both questions answerable. Arm C is not overhead: "is 50× inference compute worth
anything once the surrogate retrains?" is a reportable result, and a null there is a clean
justification for dropping MC.

### 10.2 The case for arm A, and the counterweight

**Table 10.2 — evidence / direction / strength.**
*Purpose:* Justify spending compute on an arm whose round-1 evidence is null, honestly.
*Description:* Five rows — κ ≈ 2–3 is the measured optimum on the labelled screen (+0.8% hits at
25k, direction reproduced on both seeds); σ ranks error at matched μ at 0.105 for the chosen
dropout config; σ adds 0.002–0.016 NLL beyond a μ-lookup table; κ = 2 costs nothing generatively
(section 8.1, 8.2 — in fact +3–5 points of validity); against which the in-vitro set showed the
spread matching a constant variance to within 0.002, and the three-round replay showed no κ > 0
catching up.
*Takeaway:* The positive evidence is consistent and small; the negative evidence is the more
relevant kind, because the replay retrains and the in-vitro set is a real distribution shift. What
keeps arm A worth running is that the replay is y-scale, starts its grid at κ = 5, picks from a
fixed hit-rich labelled pool, and never lets κ touch the reward the policy trains on — all four of
which arm A fixes. Arm A is therefore a genuine test rather than a repetition, and it risks compute
and nothing else.

### 10.3 The diagnostic that makes either outcome interpretable

**Table 10.3 — mean SD on the just-docked molecules, before and after the refit, per round.**
*Purpose:* Separate "uncertainty did not help" from "uncertainty does not behave as assumed".
*Description:* Per round, the mean MC spread on the molecules selected that round, evaluated with
the round's surrogate and again with the refitted one; alongside the same quantity on a held-out
sample for reference.
*Takeaway:* The whole mechanism κ relies on is that the spread collapses where labels arrive. If
it does not fall, κ cannot help in principle, and arm A has produced a mechanism rather than only
an outcome. This is cheap to log and should be specified before the runs start.

### 10.4 What changes in the code if arm C wins

**Table 10.4 — change / file.**
*Purpose:* Make the production path concrete.
*Description:* A deterministic path in the surrogate (`model.eval()`, one forward, no copies/T
machinery, no τ — `finetune_minimol/src/deterministic_vs_mc.py::deterministic_pass` is the
reference, including its assertion that no `nn.Dropout` is left in training mode); β re-derived on
the prior set from deterministic scores; dock-set selection becomes diversity-only; and the
acquisition stops being UCB.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §9.4.
*Takeaway:* With κ = 0 and no MC the acquisition is the mapped posterior mean, and exploration
comes from the GFlowNet temperature alone — the chapter should say so rather than keeping the name
UCB. Dropout stays in the method as a regulariser, which section 3.4's fit table justifies
independently of any uncertainty use.

**Conclusion.** Three arms at K = 1000 go forward: κ = 2 with T = 50, κ = 0 with T = 50, and κ = 0
with a single deterministic pass. A vs B isolates the uncertainty bonus, B vs C isolates MC
averaging, and β is re-derived per arm so neither comparison is confounded by the reward shape. The
per-round SD diagnostic is what turns either result into a mechanism.

---

## 11. Limitations

**Purpose.** Collect every limitation that qualifies a number in this chapter, so none has to be
discovered by a reader.

### 11.1 One set does five jobs

**Table 11.1 — use / consequence.**
*Purpose:* State the chapter's main optimism.
*Description:* The 230,887-molecule screen is used for the stage-1 objective, for fitting τ, for
choosing the dropout rates, for choosing κ, and for reporting.
*Source:* design doc "Limitations to state in the thesis" (L349).
*Takeaway:* Reported performance is therefore optimistic, and the κ gain of under 1% is the number
most exposed to it. The in-vitro set is the only genuinely untouched evaluation and was never
optimised against — which is also why its null result on the spread carries weight.

### 11.2 Seeds

**Table 11.2 — what has replicates and what does not.**
*Purpose:* Mark which conclusions rest on a single run.
*Description:* Two surrogate seeds everywhere on the training side (stage-2 grid, κ replay, the
screen κ table and the deterministic comparison); **one** GFlowNet seed, 42, for all 24 ladder
arms, with no seed-43 replicate yet.
*Takeaway:* Every κ conclusion is two-seed; every K conclusion is one-seed. The K = 300 → 1000
jump at predicted ≥ 4 (126 → 191, +52%) is the number most in need of a replicate, and the
ExactGP ladder's precedent — one of four seeds failing to fill its pool at K = 300 — is the reason
to take that seriously.

### 11.3 What one round against a stub oracle cannot show

**Table 11.3 — question / why the ladder cannot answer it.**
*Purpose:* Bound the ladder's scope.
*Description:* Rows for: whether the policy collapses over rounds; whether uncertainty shrinks
where labels arrive; whether a κ rejected at one temperature would pay at another after
retraining; and whether predicted counts survive real docking.
*Takeaway:* A ladder arm is a health check on one round, not a measure of hit discovery. That is
precisely the gap the three arms of section 10 exist to fill, and it is the reason the ladder's κ
null is reported as a floor rather than a verdict.

### 11.4 Counting noise

**Table 11.4 — column / Poisson σ.**
*Purpose:* Keep small-count differences from being over-read.
*Description:* At n ≈ 190 (≥ 4) the Poisson σ is about ±14; at n ≈ 15 (≥ 5) about ±4; at n ≈ 800
(≥ 3.5) about ±28.
*Takeaway:* The ≥ 5 column cannot resolve any difference in table 8.1, including the K = 300 → 1000
jump; the ≥ 4 column can resolve K effects but not the κ comparison. Conclusions in sections 8.1
and 8.5 are stated at the ≥ 4 level for this reason.

### 11.5 Predicted-to-true precision is an upper bound

**Table 11.5 — precision of a predicted threshold on the screen.**
*Purpose:* Qualify every "expected hits" figure derived from predicted counts.
*Description:* On the labelled screen, predicted ≥ 4 is 74.5% truly ≥ 5 and predicted ≥ 5 is 93.3%
truly ≥ 5.
*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8.
*Takeaway:* Those precisions are measured on screen molecules, which the surrogate's training
distribution resembles, while the ladder's pools are novel GFlowNet output. They are therefore an
upper bound, and the "~570 at ≥ 4 from a 300k pool" projection in section 8.4 inherits that
optimism.

**Conclusion.** The chapter's weakest points are that one labelled screen does five jobs, that
every generative conclusion rests on a single GFlowNet seed, and that the quality ceiling is the
surrogate's rather than the policy's. None of these undermines the two main results — K moves the
pool and κ does not, and one deterministic pass replaces a hundred stochastic ones — but each
bounds how far those results can be carried. The three arms of section 10, with replicates, are
what would close the first two.
