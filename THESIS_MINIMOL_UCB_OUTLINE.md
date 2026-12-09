# Thesis outline: the MC-dropout MiniMol surrogate and its UCB reward

Outline only. Eight sections, each with a **Purpose**, numbered subsections and a **Conclusion**.
Each figure or table gets a short description, a one-line takeaway and its source. Tables already
computed are reproduced in full; the rest are only specified here, so their descriptions are
deliberately thin and their numbers stay in the sources until the figures are final.

Figures named under `thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb/` were drawn 2026-12-03,
in folders named for the subsection they belong to, each beside the script that draws it (see that
folder's `README.md`); those under `finetune_minimol/reports/` predate this outline.

Repos: `~/activelearning` (reward, acquisition, GFlowNet arms) and `~/finetune_minimol` (surrogate
training, replays). Governing design docs: `MINIMOL_UCB_KLADDER_PLAN.md` and
`finetune_minimol/MC_DROPOUT_MINIMOL.md`.

Companion still to write: a MiniMol `K_selection.md` matching the GP arms'
`thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/gp-arms/K_selection.md`,
the natural home for the prose behind sections 5 and 7.

---

## 1. Why a neural-network surrogate, and why uncertainty had to come with it

**Purpose.** Motivate the neural-network surrogate by scalability and by the weight the mean
carries in selection, then explain why an uncertainty term is kept and why it comes from MC dropout.

### 1.1 Scalability

Prose only. An exact GP fits at most about 40k molecules, and a sparse variational GP takes more
only by summarising them through about 1k inducing points. A neural network trains in minibatches
with no such bottleneck.

### 1.2 The mean largely drives selection

Prose only. On the scored Validation molecules, the log GIBBON ranking follows the predictive mean
closely for ExactGP and ELBO (top-100 overlap 0.84 and 0.92 with ranking by the mean) and much less
for PLL (0.42). A stronger predictive model *may* therefore select better molecules, which is the
reason to try a neural network. This is a hypothesis, not an established result.

*Source:* thesis `tab:surr-gibbon-drivers`; `analyze_gibbon_drivers/compare_rankings.py`.

### 1.3 Why keep uncertainty, and why MC dropout

Prose only. Active learning should not only exploit what the model already believes, since the model
can be wrong in regions it has not seen. UCB, `mean + κ·σ`, is the simplest way to add this: the mean
stays in charge and κ states explicitly how much the uncertainty counts. Whether it helps is tested
against a greedy baseline (sections 6 and 7).

MC dropout supplies σ. MiniMol already has dropout layers, so one trained model gives an uncertainty
estimate with no architectural change, where an ensemble would mean training several. Keeping dropout
on at inference and taking the mean and spread over T stochastic passes can be read as approximate
Bayesian inference. The cost is T forward passes per molecule.

*Cite:* Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model
Uncertainty in Deep Learning. *Proceedings of the 33rd International Conference on Machine
Learning (ICML)*, PMLR 48:1050–1059. arXiv:1506.02142.

**Conclusion.** Gaussian processes scale poorly with training data and neural networks do not. Since
the log GIBBON ranking is largely driven by the predictive mean, a stronger predictor may improve
selection. UCB with MC-dropout σ retains a notion of uncertainty from a single trained model.

---

## 2. The surrogate: data, target, fit, and how it compares with the GPs

**Purpose.** Fix what the network is trained on, what it predicts and how its fit settings were
chosen, then test the hypothesis of section 1.2: does it predict better than the GPs?

Terms: *Validation* is the 230,887-molecule labelled screen; *enriched* is pProp ≥ 3.5 and a *hit*
is pProp ≥ 5, as elsewhere in the thesis.

### 2.1 The training set

*Assumes:* the held-out sets have already been introduced earlier in the thesis.

**Figure 2.0 — pProp and y distributions of the training set.** Two log-count histograms of
`ampc_svgpscale_300000`: pProp with the 3.5 enrichment threshold marked, and y. The set is 300,000
molecules from the 10M library, keeping every molecule at pProp ≥ 3.5 and filling the rest from
seven 0.5-wide bands below 3.5 by farthest-point sampling on MiniMol features, the budget split
evenly and the two bands too small for their share taken whole.

*Takeaway:* Deliberately enriched in higher pProp relative to the library, and not a uniform sample.

*Source:*
`thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb/2_1_training_set/train_distribution.png`,
drawn by `plot_train_distribution.py` beside it.

### 2.2 The target: normalised pProp, not `y`

*Assumes:* the reward mapping `y = g(pProp)` from pProp to binding probability has already been
presented earlier in the thesis.

Prose only. `g` compresses much of the pProp range into very small `y` values, so most training
molecules look nearly alike on `y`, and it turns over at pProp 6.32, so two different docking ranks
can share one `y`. pProp keeps both distinctions. The GPs regress on `y`; the network's `y` is
recovered by applying `g` to its prediction.

### 2.3 The loss and the batches

**The loss** is `MSE + w_pair × pair` on the z-scored pProp, unweighted over molecules, where

pair = mean over all pairs (i, j) in a batch of | (ŷ_i − ŷ_j) − (t_i − t_j) |

so the predicted gap between two molecules should match their true gap. The class imbalance is
handled by batch composition instead of loss weights. Stratified batching was not compared with
shuffled batches, so its benefit is assumed rather than measured.

**Table 2.3 — places per 12,000-molecule batch under the stratified sampler.** Places allocated to
the high band at 118, 2,000 and 5,000 available enriched molecules, at `--high-fraction 0.25`, with the four
fallback rules. No run compared this against ordinary shuffled batches, so the benefit is assumed
rather than measured.

*Takeaway:* A quarter of every batch is filled top-down from the tail, so enriched molecules per batch do not
depend on how thin the tail is.

*Source:* design doc L99–143; `src/batch_sampler.py`.

*Source for the loss:* `finetune_minimol/src/train_surrogate.py` (`surrogate_loss`),
`src/losses.py` (`pairwise_distance_loss`).

### 2.4 The fit sweep and the chosen model

**Objective.** The sweep (Bayesian search) maximised `r2_spearman_enriched_screen`, an equal-weight
mean of two numbers measured on the 230,887-molecule screen, with pProp as the target:

objective = ½ × R²(all screen molecules) + ½ × Spearman(molecules at pProp ≥ 3.5)

R² is the unweighted coefficient of determination and carries the squared-error fit; the Spearman
term carries the ordering in the tail, where acquisition happens. Each run used seed 0 and one
prediction pass with dropout off.

**Table 2.4 — the swept hyperparameters and their ranges.** The eight swept settings, with range
and sampling distribution.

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
`eta_min` 1e-8. Weight decay was fixed at 0.01, above zero as MC dropout requires, because an
earlier 119-trial sweep found no trend across its top 20 runs over about a 450× range; that sweep
used the `y` target, a different objective and different batching, so the insensitivity is carried
over rather than re-tested here.

*Takeaway:* The ranges were set by judgement, no earlier run having tuned this batch size, target,
sampler and loss together.

*Source:* `finetune_minimol/MC_DROPOUT_MINIMOL.md` (second-sweep ranges);
`finetune_minimol/sweeps/bayes_surrogate_pprop_v1.yaml`.

**Table 2.5 — the sweep's spread, and the chosen run against it.** Quantiles over the 84 scored
runs of sweep `6b17tucr` for the objective, screen R², tail Spearman and bias on hits; then run
`33upc4hk`'s 14 metrics with its rank out of 84 and the sweep median. Every run underpredicts hits,
the bias that reappears as the surrogate's ceiling in section 5.3.

*Takeaway:* The top is flat within seed noise, and `33upc4hk` was taken at rank 6 for its tail
metrics rather than its bulk R².

*Source:* `finetune_minimol/reports/surrogate_stage1_sweep_6b17tucr.md`.

Earlier objectives that failed are listed in an appendix rather than here (design doc §§10.14,
10.17, 10.18).

The model carried forward uses run `33upc4hk`'s fit settings and the dropout rates of section 3
(trunk 0.05, head 0.2), seed 0.

### 2.5 Fit against the Gaussian processes

**Table 2.6 — fit on Validation, all models on the `y` scale.** The network's value is `g` applied
to its mean pProp over T = 100 passes.

| model | training molecules | RMSE | RMSE, enriched + hits | R² | Pearson | Spearman | AUC, enriched vs bulk | hits in top-N |
|---|---|---|---|---|---|---|---|---|
| ExactGP | 20,000 | 0.101 | **0.163** | 0.615 | 0.825 | 0.748 | 0.933 | 0.751 |
| ELBO | 20,000 | 0.093 | 0.167 | 0.677 | 0.850 | 0.815 | 0.940 | 0.756 |
| PLL | 20,000 | 0.087 | 0.167 | 0.719 | 0.860 | 0.850 | 0.942 | 0.757 |
| MiniMol network | 300,000 | **0.081** | 0.170 | **0.753** | **0.872** | **0.884** | **0.947** | **0.765** |

N is the number of hits in Validation (15,887). Enriched + hits is the 30,887 molecules at pProp ≥ 3.5.

*Takeaway:* The network predicts the library better overall and ranks it better, while accuracy at the
top is about equal across all four models: on the enriched molecules and hits its RMSE is 0.170 against
0.163 to 0.167 for the GPs, and it places only slightly more hits in the top-N. Whether this leads to
better selection has to be shown by the active-learning results.

*Caveats, to state beside the table:* the network trains on 15 times more molecules, so this does
not separate model capacity from data size; its fit settings and dropout rates were chosen on
Validation, which the comparison therefore favours; and it is a single seed.

*Source:* `analyze_surrogate_fit/compare_fit.py`.

**Conclusion.** The network predicts pProp and is trained on 300k molecules with stratified batches.
It predicts and ranks Validation better than the three GPs overall, with about equal accuracy at the
top. Whether it selects better molecules is for the active-learning results to show.

---

## 3. Dropout as the uncertainty mechanism

**Purpose.** Establish how σ is computed, how the dropout rates were chosen, how much σ is worth, and
whether it survives a shift in distribution.

### 3.1 How σ is computed

T stochastic passes ŷ_t(x), with dropout left on, give

mean(x) = (1/T) Σ_t ŷ_t(x),  σ²(x) = (1/T) Σ_t ŷ_t(x)² − mean(x)²

σ(x) is the spread across passes: it differs between molecules and measures how much the prediction
depends on which units are dropped. UCB is `mean(x) + κ·σ(x)`. σ is used to order molecules, not as an
error bar: it is several times smaller than the actual error.

T = 50 passes are used for the training reward and T = 100 for choosing what to dock (appendix).

*Cite:* Gal and Ghahramani (2016), full reference in section 1.3.

*Source:* `MC_DROPOUT_MINIMOL.md` §4.

### 3.2 Choosing the dropout rates

Prose and one figure. Trunk {0, 0.02, 0.05, 0.1} × head {0.05, 0.1, 0.2, 0.5}, two seeds each, 32
models, scored on Validation. The planned rule was lowest NLL. **It was replaced after the results had
been seen** (28 of the 32 models in), so the choice is exploratory rather than pre-registered; the last
four models did not change it. NLL was dropped because it mostly measures the mean, while dropout was
being chosen for σ. The replacement rule: split the molecules into 50 equal groups by predicted mean,
take the Spearman correlation of σ with absolute error within each, average, and keep the fit close to
the best.

**Figure 3.1 — `fig1_selection`.** The grid under the σ-ranks-error criterion beside the grid under
RMSE, with the chosen cell (trunk 0.05, head 0.2) marked.

*Takeaway:* The chosen cell is best on neither axis and close on both: σ criterion 0.105 against a best
of 0.113 (`0.02/0.1`), RMSE 0.654 against a best of 0.650. With two seeds, differences of about 0.01
are not established.

*Source:* `finetune_minimol/reports/thesis_figures/fig1_selection.{png,pdf}`;
`reports/surrogate_stage2_dropout_grid.md`.

### 3.3 What σ is worth

**σ largely follows the mean.** At the chosen rates their rank correlation is 0.80 (0.67–0.90 across
the grid), which limits how far `κ·σ` can reorder molecules.

**Table 3.1 — error by σ at similar predictions.** Within each of 50 groups of molecules with similar
predicted pProp, molecules are split into fifths by σ and each fifth is pooled across groups.

| σ fifth | lowest | 2 | 3 | 4 | highest |
|---|---|---|---|---|---|
| RMSE (pProp) | 0.56 | 0.59 | 0.63 | 0.68 | 0.78 |
| share among the largest 10% of errors | 6.7% | 7.6% | 9.1% | 11.2% | 15.5% |

*Takeaway:* At the same predicted value, the least certain fifth has 39% higher error than the most
certain. σ carries information beyond the mean, but the gradient is gentle.

**Where it works.** The within-group correlation peaks at about 0.25 near a predicted pProp of 1.5 and
is near zero in the highest group (mean predicted pProp about 5.3), the end that selection draws from.

**Figures 3.2–3.3 — `figA1_across_range`, `fig2_usefulness`.** The correlation across the predicted
range, and the error by σ fifth of Table 3.1.

*Source:* `reports/surrogate_stage2_dropout_grid.md`; `src/analyze_stage2.py`;
`reports/thesis_figures/` (`captions.md`, `numbers.json`).

### 3.4 Under distribution shift

Prose only. The in-vitro set (1,521 molecules) is a genuine distribution shift. The Spearman
correlation of σ with absolute error, within groups of similar predictions, is 0.095 and 0.105 for the
two seeds (10 groups), against 0.105 on Validation (50 groups). Over the whole set it is 0.23.

*Takeaway:* On the in-vitro set σ orders errors about as well as it does on Validation: weakly, but not
lost. The set is small.

*Source:* `analyze_surrogate_fit/invitro_sigma_rank.py`.

**Conclusion.** Dropout rates are trunk 0.05 and head 0.2, chosen on how well σ ranks errors among
molecules with similar predictions, by a rule adopted after seeing the results. σ carries real but weak
information, largely follows the mean, and keeps about the same ranking ability on the in-vitro set.
These frame every κ result that follows.

---

## 4. Choosing κ

**Purpose.** Choose the UCB weight κ against labels: whether it changes the ranking, whether that finds
more hits, and whether the answer survives retraining. Scores here are on the pProp scale unless
stated; section 5.6 explains why.

### 4.1 Does κ change the ranking?

**The cap.** `g` rises only up to pProp 6.32 and then falls, so without a limit a large enough bonus
*lowers* a molecule's score. The score is therefore capped at the peak,
`a = g(min(mean + κ·σ, 6.32))`, so the uncertainty bonus can raise a score but never lower it.
Molecules at the cap tie, and ties are broken at random (the values reported are expectations).
Tables 4.1 and 4.2 and Figure 4.1 use the cap; the replay of section 4.3 and the results of
section 5 were computed without it. At κ = 2 no screen molecule passes the peak under the
initial surrogate, though some do after retraining (at most 151 in rounds 2–3 of the replay).

**Table 4.1 — does κ change the reward ranking on pProp?** The labelled screen ranked by the capped
score, with overlap against the κ = 0 top N and the average σ of the picks, as a mean of two seeds.

Six of the nine computed weights are shown: greedy, the chosen κ = 2, the screen optimum at 3 and
4, and two in the degenerate regime. The CSV beside the script holds κ 1, 5 and 50 as well.

| κ | 0 | 2 | 3 | 4 | 10 | 20 |
|---|---|---|---|---|---|---|
| overlap, top 10k | 100% | 96.9% | 95.1% | 93.0% | 54.7% | 10.7% |
| overlap, top 25k | 100% | 95.4% | 92.8% | 90.3% | 77.3% | 26.8% |
| average σ of top 10k | 0.227 | 0.230 | 0.232 | 0.234 | 0.254 | 0.231 |
| screen molecules with mean + κ·σ > 6.32 (of 230,887) | 0 | 0 | 147 | 1,185 | 18,282 | 93,058 |

*Takeaway:* Small κ shifts the ranking slightly towards higher σ. At very large κ more molecules tie
at the cap than there are places, so the picks among them are effectively random.

*Source:* `4-2-mcdropout-minimol-ucb/7_1_does_kappa_change_ranking/kappa_ranking_pprop.py` and the
CSV beside it.

### 4.2 Does that find more hits?

**Figure 4.1 — extra hits over greedy against κ, at a fixed 50k docking budget, by pool size.**
Rank a pool by the capped score of section 4.1, dock the top 50,000, count true hits; the axis is
that count minus the κ = 0 count for the same pool, in molecules. Pools are random subsamples of
the 230,887-molecule screen (60k, 100k, 150k, all), so composition is held fixed and only size
varies; seeds averaged, and three subsample draws averaged. κ grid 0, 0.5, 1, 1.5, 2, 2.5, 3, 4,
5, 7.5, 10. One panel per hit definition.

Pool size, not budget, is the second variable because the rounds dock a fixed 50,000 from a
generated pool whose size is a design choice. An earlier version varied the budget on the whole
screen and quoted a gain of 129 molecules that holds only at one geometry.

| pool (fraction docked) | greedy ≥ 5 | κ = 2, ≥ 5 | greedy ≥ 3.5 | κ = 2, ≥ 3.5 |
|---|---|---|---|---|
| 60k (83%) | 4,123 | +0 | 8,010 | +1 |
| 100k (50%) | 6,774 | +5 | 12,933 | +29 |
| 150k (33%) | 10,050 | +18 | 18,841 | +93 |
| 231k, all (22%) | 15,194 | +42 | 26,808 | +129 |

*Takeaway:* What κ is worth is set by how much of the pool is docked. At 83% docked the ranking
decides almost nothing and κ = 2 is worth 0 and 1 molecules; the gain grows monotonically as the
pool grows, to 42 and 129 against the whole screen. Only the largest pool is selective enough for
a large κ to do harm — its curves turn over near κ = 4, while the smaller pools stay flat or rise
to κ = 10.

*Design consequence:* generate a pool several times the docking budget, or the uncertainty term is
wasted effort at any κ.

*The ceiling.* The screen holds 15,887 molecules at pProp ≥ 5 and 30,887 at ≥ 3.5 in total, so
greedy against the full pool already takes 96% and 87% of every hit there is. The screen is also
itself an enriched, greedily selected set, so it under-represents the uncertain regions κ exists
to exploit: these counts are a floor, not an estimate. Among molecules at pProp ≥ 3.5 the mean's
own Spearman against truth is only 0.645, so there is little headroom for a correction term of any
kind.

*Source:* `4-2-mcdropout-minimol-ucb/4-2-4-the-ucb-weight-kappa/3-kappa-on-the-screen/
hits_vs_kappa.png`, drawn by `plot_hits_vs_kappa.py` over the screen CSV and both seeds'
`predictions_screen.csv`.

### 4.3 Retraining, and why it is not settled here

Every κ result above scores a **frozen** surrogate, so the obvious question is whether the choice
survives a model that moves. It is not answered here: the multi-round arms of chapter 6 answer it
properly, with the surrogate refit between real docking rounds, and anything this chapter could
say would be superseded by them.

A three-round replay with true labels standing in for docking was run and used to sit here. It is
appendix material now — it neither changes the decision nor could have, since it ends holding 92%
of the pool's hits. See "The three-round pProp replay" below.

### 4.4 The decision and its limits

Prose only. **κ = 2.** On the screen, κ = 3 wins at pProp ≥ 5 by a handful of molecules out of about
14,100 and κ = 2 wins at pProp ≥ 3.5 by a clearer margin; both orderings reproduce across the two
seeds. Under retraining, κ = 2 does no worse than κ = 0. In both tests the gain is under 1%.

Limits:
- The retraining test compares only κ = 0 and κ = 2 on the pProp scale, with two seeds.
- By round 3 both arms hold about 92% of the pool's hits, leaving little room to separate them.
- Its κ = 0 is the T = 100 dropout mean, not the single deterministic pass of section 6.
- The screen is a fixed labelled pool far richer in hits than the library.
- κ is tested here as a selection rule, not as the reward the policy trains on.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §7.3; Table 4.3.

**Conclusion.** κ = 2 is carried forward: it is at or near the best κ on the labelled screen and ends
slightly ahead of κ = 0 under retraining, with a gain too small to claim that exploration helps.

---

## 5. The K ladder, and where the frontier ends

**Purpose.** Report the eight GFlowNet arms on the pProp-scale score, locate the end of the useful K range, and show
κ is inert at every K in the generative setting as well as the selective one.

**Table 5.0 — the two quantities both called β.** Two rows: κ, the UCB weight, which changes
*which* molecules score high, and β, the GFlowNet temperature, which changes *how strongly* the
policy prefers high scores, with what sets each and where each is used. `log R = β · max(log a(x),
floor)` makes the policy sample from `p(x) ∝ exp(β log a(x))`, so the acquisition defines a density
and the policy never argmaxes. Sections 4 and 5 depend on keeping the two apart.

*Takeaway:* κ reorders candidates and β only sharpens that order, and since κ changes the score
spread, β is re-derived for every κ.

*Source:* `MC_DROPOUT_MINIMOL.md` L198–230, L489.

### 5.1 Eight arms, by predicted pProp

**Table 5.1 — counts out of each 100,000-molecule pool, T = 100 mean predicted pProp.** Desalted,
5,000 steps; seed 42 at all four rungs, with a seed-43 replicate at K = 300 and K = 1000, the two
rungs the chapter's conclusions rest on. The chapter's central result table.

| κ | K | seed | ≥ 3.5 | ≥ 4 | ≥ 4.5 | ≥ 5 | max | median |
|---|---|---|---|---|---|---|---|---|
| 0 | 30 | 42 | 304 | 48 | 16 | 5 | 5.42 | 0.82 |
| 2 | 30 | 42 | 299 | 57 | 16 | 4 | 5.40 | 0.82 |
| 0 | 100 | 42 | 440 | 95 | 22 | 6 | 5.57 | 0.85 |
| 2 | 100 | 42 | 455 | 100 | 26 | 6 | 5.30 | 0.88 |
| 0 | 300 | 42 | 632 | 126 | 25 | 5 | 5.41 | 0.90 |
| 0 | 300 | 43 | 568 | 119 | 30 | 8 | 5.58 | 0.89 |
| 2 | 300 | 42 | 621 | 132 | 25 | 8 | 5.30 | 0.92 |
| 2 | 300 | 43 | 547 | 117 | 34 | 7 | 5.30 | 0.89 |
| 0 | 1000 | 42 | 737 | 191 | 47 | 16 | 5.49 | 0.93 |
| 0 | 1000 | 43 | 908 | 215 | 68 | 25 | 5.56 | 0.99 |
| 2 | 1000 | 42 | 812 | 187 | 50 | 15 | 5.39 | 0.94 |
| 2 | 1000 | 43 | 797 | 219 | 55 | 16 | 5.41 | 0.95 |

*Takeaway:* K moves every column while κ moves none beyond Poisson noise, and **both findings
replicate on seed 43**.

The replicate also shows that between-seed spread exceeds Poisson, so Poisson is a floor on the
noise in these counts rather than an estimate of it. The policy reaches where the prior never does —
the prior set has zero molecules at ≥ 5 out of 83,811 — so ≥ 3.5 is enriched about tenfold at
K = 1000. Lean on the ≥ 4 column; the ≥ 5 counts are too small to resolve.

*Source:*
`outputs/ampc/k_ladder_minimol_pprop/kladder_minimol-pprop-ucb{0,2}-desalt_K*_s{42,43}_steps5000/
pool_pprop_samples_round_0001.npy`; jobs 12037795, 12037796, 12042085 (seed 42) and 12059164
(seed 43).

### 5.2 What K costs

**Table 5.2 — generation health by arm.** Validity over training steps 4,901–5,000, generation
yield, duplicate rate and attempts to fill 100,000, pricing the counts of section 5.1. Seed 43 is
reported at the two rungs where it was run. κ = 2 holds more validity than κ = 0 at every K above
30, so the uncertainty term is mildly *beneficial* generatively even though it moves no count —
but the seed-43 replicate weakens this at K = 1000, where κ = 0's own validity moved more between
seeds than the κ gap, so the claim holds at K = 100–300 and is unresolved at K = 1000.

| κ | K | seed | validity | yield | duplicate rate | attempts |
|---|---|---|---|---|---|---|
| 0 | 30 | 42 | 0.954 | 0.962 | 2.5e-04 | 103,936 |
| 0 | 100 | 42 | 0.863 | 0.878 | 2.3e-04 | 113,920 |
| 0 | 300 | 42 | 0.802 | 0.830 | 2.2e-04 | 120,448 |
| 0 | 300 | 43 | 0.791 | 0.823 | 2.1e-04 | 121,472 |
| 0 | 1000 | 42 | 0.641 | 0.702 | 2.2e-04 | 142,464 |
| 0 | 1000 | 43 | 0.740 | 0.777 | 2.3e-04 | 128,640 |
| 2 | 30 | 42 | 0.954 | 0.966 | 2.8e-04 | 103,552 |
| 2 | 100 | 42 | 0.913 | 0.933 | 3.0e-04 | 107,136 |
| 2 | 300 | 42 | 0.829 | 0.853 | 3.1e-04 | 117,248 |
| 2 | 300 | 43 | 0.815 | 0.841 | 2.4e-04 | 118,912 |
| 2 | 1000 | 42 | 0.693 | 0.755 | 1.9e-04 | 132,480 |
| 2 | 1000 | 43 | 0.705 | 0.743 | 1.9e-04 | 134,528 |

*Takeaway:* Validity falls steeply while the duplicate rate stays flat, so the policy is producing
chemistry that fails the filters rather than collapsing onto a few molecules.

*Source:* the arms' `training_steps_round_0001.csv` and `generation_summary_round_0001.json`.

**Figures 5.1–5.8 — the eight ladder panels, pProp scale.** Validity and synthesizability against K, duplicate rate,
log score during training, pool predictions, marginal acceptance and within-pool similarity; the marginal-acceptance panel parses the Slurm log copied into each arm folder. Within-pool
similarity rises only slightly with K, and κ = 2 sits above κ = 0 on validity and acceptance at
every K above 30.

*Takeaway:* Marginal acceptance is flat across the whole pool fill at every K, so the policy is not
depleting a finite set of acceptable molecules.

*Source:* `thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb/9_2_pprop_what_K_costs/` — the same
eight filenames as Figures A.5–A.12, drawn by
`thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-pprop/` with
`MINIMOL_FIG_OUT` set.

**Table 5.2b — diversity of the molecules that matter.** The predicted-≥ 4 subset only, Morgan
r = 2 / 2048 bits: median pairwise Tanimoto, median nearest-neighbour and the fraction above 0.7,
from K = 30 to K = 1000. Checks concentration among the high-prediction molecules a dock set would
be drawn from, and is the table to cite when claiming the K = 1000 pool is usable as one.

*Takeaway:* The subset forms small neighbourhoods inside a still-diverse set, so the count gain from
K is new chemistry rather than near-duplicates.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8.

### 5.3 The ceiling belongs to the surrogate, not to K

**Table 5.3 — maximum prediction per arm against the surrogate's own ceiling.** The maximum T = 100
mean predicted pProp per arm against the model's maximum prediction over the whole 230,887-molecule
screen and the screen's true maximum, plus the stage-1 finding that every sweep run underpredicts
hits. The single most important limitation on the programme, connecting back to section 2.4; active
learning is the intended route to a better surrogate and is not tested here.

*Takeaway:* The ceiling is the regression's tail compression rather than the policy's reach, so more
K cannot break it — only a better surrogate can.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8; `reports/surrogate_stage1_sweep_6b17tucr.md`.

### 5.4 Scale the pool, not K

**Table 5.4 — 300,000-molecule pool against K = 3000.** The ≥ 4 rate is a property of the trained
policy, so a 300k pool at K = 1000 yields roughly twice what K = 3000 would at 100k, and at better
validity; against which generation and T = 100 scoring scale linearly and the attempt budget must
rise above its current 500,000. Validity was *not* the reason to stop the ladder — extrapolated, it
would have been survivable at K = 3000.

*Takeaway:* Raising `sampler.n_samples` needs no retraining, so the one thing K buys is available
more cheaply.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8.

### 5.5 κ is inert generatively, not only selectively

**Figures 5.9–5.10 — survival curves of predicted pProp.** Molecules above a predicted-pProp cut
against the cut, log count axis, cut from 3.0 to 5.6: four panels, one per K, and all eight arms on
one axis with line weight for K and colour for κ. Their purpose (plan md §7.4) was to detect an
interaction a static selection experiment cannot see — β amplifies log-score differences, so a
reordering inert under a flat reward might not be under a steep one. None appeared at any of the
four temperatures.

*Takeaway:* The two κ curves coincide across the whole range at every K, so κ's null is about the
distribution and not where the threshold was put.

*Source:* `4-2-mcdropout-minimol-ucb/9_5_kappa_inert_generatively/survival_curves_by_K.png` and
`survival_curves_all_arms.png`, drawn by `plot_survival_curves.py` over the arms' pool passes.

### 5.6 An earlier ladder on the `y` scale, and why it was discarded

The ladder was first run with the UCB formed on `y`, each pass mapped through `g` before taking the
mean and SD: sixteen arms, κ {0, 5, 10, 50} × K {30, 100, 300, 1000}. K had a strong effect and
κ almost none. Those arms are in the appendix (Tables A.9-A.11, Figures A.5-A.12).

The score was rebuilt to take both moments on pProp for the plain reason that pProp is what the
network predicts. `g` is a fixed, non-monotone map into hit-rate units; taking the moments after it
mixes the map's curvature into the SD, so the uncertainty stops describing the quantity the model
was trained to estimate. The native scale is the informative one, and nothing stronger than that is
claimed.

In particular the scale is *not* offered as the reason κ was inert. κ = 2 changed nothing on
the pProp ladder either (section 5.5, and the conclusion below), and on the 83,811-molecule prior
set the two scales reorder a top-1000 selection almost identically at that weight: 91.9% overlap
with the κ = 0 picks on `y` against 90.1% on pProp. The inertness of κ is a result about
κ, not about the scale.

The rebuilt score takes both moments on pProp and maps through `g` once,
`a = g(mean_t[pProp_t] + κ·SD_t[pProp_t])`, in place of
`a = mean_t[g(pProp_t)] + κ·SD_t[g(pProp_t)]`. The reward stays in hit-rate units, so K keeps its
meaning. β and the floor are re-derived from the new score for every arm, and the scores were
verified against the saved passes.

**Conclusion.** K = 1000 is the best of the four rungs tested and is good enough rather than
optimal: it fills a 100k pool inside the attempt cap, enriches ≥ 3.5 about tenfold over the prior,
and yields a set at predicted ≥ 4 whose diversity is healthy. κ = 2 changes nothing at any K, so the
κ question is closed generatively as well as selectively. The ladder stops here because the quality
ceiling is the surrogate's, and the count K buys is cheaper from a larger pool.

---

## 6. A cheap greedy baseline: one deterministic pass

**Purpose.** The active-learning experiments compare UCB against a κ = 0 greedy baseline. At κ = 0
only the mean reaches the reward, so justify computing it with one dropout-off forward pass for
speed.

### 6.1 One deterministic pass against the T = 100 mean

**Table 6.1 — three scorers on the labelled screen, mean of both surrogate seeds.** `mc100` = mean
of the stored 100 passes, `mc1` = one stored pass, `det` = one forward with the model in `eval()`.
Screen n = 230,887, of which 30,887 at pProp ≥ 3.5. The negative R² in the tail is both scorers
underpredicting the top against a small within-subset variance, which `det`'s upward warp reduces.

| scorer | RMSE all | RMSE ≥3.5 | R² all | R² ≥3.5 | ρ ≥3.5 | true ≥5 in top 25k |
|---|---|---|---|---|---|---|
| mc100 | 0.6539 | 1.1525 | 0.7941 | −1.3389 | 0.6424 | 14,006 |
| det | 0.6587 | 1.0241 | 0.7910 | −0.8470 | 0.6470 | 14,036 |
| mc1 | 0.6792 | — | — | — | 0.6213 | 13,752 |

Agreement with `mc100`: `det` ρ = 0.998 and top-1k overlap 0.87; `mc1` ρ = 0.985 and overlap 0.59.
Throughput: 12,600 molecules/s for `det` against about 126 effective for T = 100.

*Takeaway:* The deterministic pass matches the T = 100 mean's ordering and is comparable to it against
ground truth, slightly worse overall and slightly better in the tail, at a hundredth of the cost; a
single *stochastic* pass does not match it. The comparison is with T = 100, whereas arm A trains on
T = 50 (section 7.1).

**The cap.** No screen molecule exceeds 6.32 under the deterministic pass in either seed (maximum
6.27), so the cap of section 4.1 does not bind under the initial surrogate. This is to be rechecked
after retraining.

*Source:* `finetune_minimol/reports/deterministic_vs_mc/summary.csv`;
`src/deterministic_vs_mc.py`, `scripts/deterministic_vs_mc.sbatch`, job 12042383.

### 6.2 What does not transfer between the two scorers

**Table 6.2 — mean (`det` − `mc100`) by prediction band, with the MC SD.** Seed 0, screen. `det`
reads higher at the top and slightly lower at the bottom by an amount that tracks the MC SD,
consistent with each thinned sub-network being a weaker model that shrinks extreme predictions — a
shrinkage averaging does not undo while the full network reaches the top freely.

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

Nesting at the 5.0 cut: predicted ≥ 5 goes 5,611 → 9,850, with 4,239 molecules only-`det` and **0**
only-`mc100`.

*Takeaway:* Perfect nesting at the threshold marks a monotone warp, not a reordering — which is why
ρ = 0.998 coexists with threshold counts differing by 75%.

*Source:* computed from `stage2_v1/e7b59f31/seed0/samples_screen.npy` and
`reports/deterministic_vs_mc/det_e7b59f31_seed0.npy`.

**Table 6.3 — quantity / why it does not transfer.** Threshold counts (every "predicted ≥ 4 / ≥ 5"
number in sections 4 and 5 is an `mc100` number); β and the floor, since the warp changes the
*shape* of the log-score distribution and not only its location; and therefore the meaning of a
given K.

*Takeaway:* Rankings transfer at ρ = 0.998 and absolute scores do not, so β must be re-derived per
scorer.

**Conclusion.** One deterministic forward pass reproduces the T = 100 mean's ordering at ρ = 0.998
and is comparable to it against ground truth (slightly worse overall, slightly better in the tail) at
a hundredth of the inference cost, so it is used as the κ = 0 greedy baseline. It is a monotone warp rather than a constant offset, so threshold counts
do not transfer and β is re-derived for it. Dropout remains a training-time regulariser.

---

## 7. What is carried forward to active learning

**Purpose.** State the two arms taken into the multi-round experiments and what their comparison can
and cannot show.

### 7.1 Two arms: UCB against a cheap greedy baseline

**Table 7.1 — the arms.**

| arm | inference | κ | role |
|---|---|---|---|
| A | MC, T = 50 | 2 | UCB |
| B | deterministic, one pass, dropout off | 0 | cheap greedy baseline |

Both arms score with the capped form `a = g(min(mean + κ·σ, 6.32))` of section 4.1; for arm B this is
`g(min(prediction, 6.32))`.

Same K = 1000, same seeds, everything else fixed; **β re-derived per arm**, since both κ and the
estimator differ (section 6.2). Report hits per round.

*Takeaway:* The arms differ in both the uncertainty bonus and the mean estimator, so a difference
between them cannot be attributed to κ alone.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §9.3.

### 7.2 The case for arm A, and the counterweight

**Table 7.2 — evidence / direction / strength.** Five rows: κ ≈ 2–3 is the measured optimum on the
labelled screen with the direction reproduced on both seeds; σ ranks error at matched μ for the
chosen dropout config; σ separates higher from lower error at matched μ, including on the in-vitro set;
and κ = 2 costs nothing generatively, in fact adding validity — against which the σ signal is weak, and
the three-round replay showed no κ > 0 catching up.

*Takeaway:* The positive evidence is consistent and small and the negative more relevant, but arm A
fixes all four of the replay's limits and risks compute and nothing else.

*Source:* as cited in sections 3, 4 and 5.

### 7.3 Sanity check: model uncertainty falls when labels arrive

**Table 7.3 — MC spread after retraining, with and without new labels.** 5,000 molecules, drawn at
random from the 10,000 picks with the highest predicted mean (κ = 0, round 1 of the replay), were
added with their labels to the 300k training set and the surrogate refit from scratch; for
comparison, σ on the same molecules was taken from a second model trained on the 300k alone with the
other seed. Values are the median per-molecule reduction in σ relative to the original model of the
stated seed, so a negative value is an increase. The 5,000 picks that were *not* added showed a
nearly identical reduction, and so did a deliberately high-σ set chosen with a large uncertainty
bonus.

| seed | retrained without new labels | retrained with new labels |
|---|---|---|
| 0 | −1.4% | 19.4% |
| 1 | 1.3% | 26.9% |

*Takeaway:* Adding the labels lowered σ substantially while retraining alone did not, which supports
reading σ as model uncertainty.

*Limitations:* two surrogate seeds and one random split; picks from a fixed labelled pool rather
than GFlowNet samples; κ = 2 on the pProp scale was not tested here.

*Source:* `4-2-mcdropout-minimol-ucb/9_3_sigma_collapse/label_sanity_check.py` and the CSV beside
it, over `finetune_minimol/outputs/holdout_refit/` (`src/holdout_refit.py`, job 12059617) and
`finetune_minimol/outputs/surrogate_pprop_v1/stage2_v1/e7b59f31/seed{0,1}/samples_screen.npy`.

**Conclusion.** Two arms at K = 1000 go forward: UCB with κ = 2 and T = 50, against a κ = 0 baseline
using a single deterministic pass, with β re-derived for each. The comparison is between the two
pipelines, not κ in isolation; the per-round diagnostic stays in the arms.

---

## 8. Limitations

**Purpose.** Collect every limitation that qualifies a number in this chapter, so none has to be
discovered by a reader.

### 8.1 One set does five jobs

**Table 8.1 — use / consequence.** The 230,887-molecule screen is used for the stage-1 objective,
for fitting τ, for choosing the dropout rates, for choosing κ, and for reporting.

*Takeaway:* Reported performance is optimistic and the sub-1% κ gain is most exposed to it; the
in-vitro set is the only untouched evaluation.

*Source:* design doc "Limitations to state in the thesis" (L349).

### 8.2 Seeds

**Table 8.2 — what has replicates and what does not.** Two surrogate seeds everywhere on the
training side (stage-2 grid, κ replay, the screen κ table and the deterministic comparison);
GFlowNet seed 42 for all 24 ladder arms, plus a seed-43 replicate of the four pProp arms at K = 300
and K = 1000 (job 12059164). The ExactGP ladder's precedent — one of four seeds failing to fill its
pool at K = 300 — is the reason this matters.

*Takeaway:* Every κ conclusion is two-seed, but the y-scale ladder and the K = 30 and K = 100 rungs
remain single-seed.

### 8.3 What one round against a stub oracle cannot show

**Table 8.3 — question / why the ladder cannot answer it.** Rows for whether the policy collapses
over rounds; whether uncertainty shrinks where labels arrive; whether a κ rejected at one
temperature would pay at another after retraining; and whether predicted counts survive real
docking.

*Takeaway:* A ladder arm is a health check on one round, not a measure of hit discovery, so its κ
null is a floor rather than a verdict.

### 8.4 Counting noise

**Table 8.4 — column / Poisson σ.** Poisson σ for the ≥ 3.5, ≥ 4 and ≥ 5 columns at their typical
counts.

*Takeaway:* The ≥ 5 column resolves nothing in table 5.1 and the ≥ 4 column resolves K but not κ,
which is why conclusions sit at the ≥ 4 level.

### 8.5 Predicted-to-true precision is an upper bound

**Table 8.5 — precision of a predicted threshold on the screen.** On the labelled screen, the share
of predicted-≥ 4 and predicted-≥ 5 molecules that are truly ≥ 5.

*Takeaway:* Measured on screen molecules the training distribution resembles, these are an upper
bound that the section 5.4 projection inherits.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §8.

**Conclusion.** The chapter's weakest points are that one labelled screen does five jobs, that the
generative conclusions rest on one or two GFlowNet seeds, and that the quality ceiling is the
surrogate's rather than the policy's. None undermines the two main results — K moves the pool and κ
does not, and one deterministic pass replaces a hundred stochastic ones — but each bounds how far
they can be carried.

---

## Still to run or build

| item | needed for | status |
|---|---|---|
| cap in `MCDropoutPPropUCB` | section 7 arms | not implemented |
| acquisition for the deterministic κ = 0 scorer, with the cap | arm B | not found in `acquisition/` |
| β and floor re-derived for each arm's scorer at K = 1000 | section 7 arms | to run after the two above |
| multi-round active learning, arms A and B | section 7 | not run |

Optional: a capped rerun of the κ = 2 replay (Table 4.3), and seed-43 replicates at K = 30 and 100.
The section 5 pools need no rerun for the cap: no κ = 2 pool molecule has mean + 2σ above 6.32.

---

## Appendix material

**Table A.1 — the dropout inventory, measured rather than assumed.** Module counts and rates: 33
trunk modules at MiniMol's default 0.02 (set to 0.05), 3 positional-encoder modules at 0.1 (left
untouched) and 2 head modules at 0.2 — 38 live modules, re-verified in `~/activelearning` at load
time, which is what rules out a differently-regularised model at scoring time.

*Takeaway:* Dropout at every depth makes the Gal–Ghahramani reading available without an
architectural change, and survival compounding as `(1−p)^16` is why the grid is asymmetric.

*Source:* design doc L505–571; `MINIMOL_UCB_KLADDER_PLAN.md` §3 parity result.

**Table A.2 — 4×4 NLL of (MC spread + 1/τ).** Trunk {0, 0.02, 0.05, 0.1} × head
{0.05, 0.1, 0.2, 0.5}, two seeds per cell, 32 models, NLL on the screen, lower better — the
calibration surface under the original selection rule.

*Takeaway:* The trunk-0 row is clearly worst, but the winner sits in a grid corner and its two seeds
differ by as much as its lead.

*Source:* `reports/surrogate_stage2_dropout_grid.md`.

**Table A.3 — 4×4 Spearman of σ against |error| at matched μ.** The screen split into 50 equal
groups by predicted mean; within each, Spearman of the MC spread against absolute error, averaged
over groups then seeds. Scores the grid on the property κ actually depends on: does the spread rank
errors among molecules the model scores alike?

*Takeaway:* NLL mostly measures the mean, so conditioning on μ is what reveals the σ signal — small,
but positive outside the trunk-0 row.

*Source:* `reports/surrogate_stage2_dropout_grid.md`; `src/analyze_stage2.py`.

**Table A.4 — 4×4 fit (RMSE and Spearman at pProp ≥ 3.5).** RMSE then tail Spearman per cell,
bounding what the σ-based choice costs in accuracy. The table to cite if anyone asks whether the
best-fitting model should have been carried forward instead.

*Takeaway:* Selecting on σ cost about 0.004 RMSE, inside two-seed noise, and the trunk-0 row fits
worst — so dropout improves the mean rather than taxing it.

*Source:* same report.

**Figures A.1–A.3 — `figA1_across_range`, `figA2_true_bin_control`, `within_mu_rank` summary.** The
within-group correlation as a function of predicted mean; the same analysis binned on the *true*
score instead of the prediction; and the 50-group average per trunk rate with seeds as points.

*Takeaway:* The signal is weakest in the narrow high-prediction band the GFlowNet samples, and
binning on the true score is the wrong control.

*Source:* `reports/thesis_figures/figA1_across_range.{png,pdf}`, `figA2_true_bin_control.{png,pdf}`,
`reports/within_mu_rank/pprop/summary.png` (+ `trunk*.png`), `reports/within_bin_rank/` (pProp) and
`within_bin_rank_y/` (y).

**Table A.5 — T = 50 against T = 100, and the scoring speed-up.** NLL, σ rank correlation and
top-1% overlap between T = 50 and T = 100 on the prior set and the screen, against the overlap
between two independent sets of 50 passes; then the 10-copies benchmark against the naive loop.
Without the copies trick a full ladder arm would not have fitted in a 3-hour allocation.

*Takeaway:* T = 50 for the training reward and T = 100 for choosing what to dock, the
independent-draws comparison being the honest bound.

*Source:* design doc L321–348; `reports/mc_batch_bench/bench_n1024_B64_T50.csv`.

### The precision term τ⁻¹ and the NLL results

Not used by UCB or anywhere in the active-learning loop; kept only because NLL needs it. τ⁻¹ is one
constant added to every molecule's variance, fitted after training on Validation.

Var[y | x] ≈ τ⁻¹ + σ²(x),  where σ²(x) = (1/T) Σ_t ŷ_t(x)² − mean(x)²

σ(x) is the spread across passes: it differs between molecules and measures how much the
prediction depends on which weights are dropped. τ is the model precision, and τ⁻¹ is one constant
added to every molecule's variance, which the network does not learn. The paper relates τ to the
prior length-scale, dropout rate, weight decay and training set size, and the length-scale is itself
a choice, so here τ is fitted after training as a single scalar minimising Gaussian NLL on the
screen with the means and spreads held fixed.

**Why NLL includes τ⁻¹ and UCB does not.** NLL scores the probability given to the observed value
and so needs the whole predictive variance; σ² is only 1–13% of the total here, so NLL on σ² alone
would mainly report that the intervals are far too narrow. UCB is mean(x) + κ·σ(x), whose second
term should favour molecules the model is less sure about, and τ⁻¹ is identical for every molecule —
under the square root it would dominate and push the ranking back towards the mean alone.

**Table 3.2 — which variance is used where.** One row per use.

| use | variance | reason |
|---|---|---|
| UCB score | σ(x) only | only the molecule-dependent part can guide exploration |
| σ-ranks-error criterion (3.2) | σ(x) only | asks what the spread itself orders |
| NLL (3.3, 3.4) and calibrated intervals | √(σ²(x) + τ⁻¹) | needs the full predictive variance |
| `gp_total_std` column | √(σ²(x) + τ⁻¹) | total SD, recorded alongside σ |

*Takeaway:* κ is defined on σ alone, so the same κ would mean something different on the total SD
and the two must not be mixed.

**Table A.6 — NLL gain over a single constant variance.** Fitted on one random half of Validation and
scored on the other.

| variance from | gain |
|---|---|
| MC spread + 1/τ | 0.001–0.013 |
| mean only, 20 groups | 0.030–0.037 |
| mean groups, each split into 5 by σ | 0.037–0.050 |

The first two rows are not an equal contest, since the lookup table learns 20 values while MC dropout
fits only τ. The third against the second is the fair test.

*Takeaway:* σ adds 0.002–0.016 NLL beyond the mean for a given model: real, but small.

In vitro, with τ refitted there, NLL equals that of a constant variance to within 0.002: σ orders
errors there but its size adds nothing to the likelihood.

### Material moved from section 4 (`y`-scale results)

**Table A.7 — overlap of each κ's top picks with κ = 0 (`y` scale).** The labelled screen ranked by
the `y`-scale UCB: the fraction of the κ = 0 top N that stays in the top N, and the mean σ of the
picks, as a mean of two seeds. Since the reward increases with the UCB score, this is also the
change in reward ranking, bar ties at the floor.

| κ | 0 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| overlap, top 10k | 100% | 96.8% | 89.6% | 73.4% | 46.8% | 23.9% |
| overlap, top 25k | 100% | 95.8% | 90.0% | 83.3% | 76.2% | 61.9% |
| mean σ of top 10k | 0.0358 | 0.0363 | 0.0379 | 0.0417 | 0.0465 | 0.0489 |

*Takeaway:* κ changes the ranking in the intended direction — the picks' mean σ rises with κ —
slightly up to κ = 5 and heavily from κ = 20.

*Source:* `finetune_minimol/reports/kappa_replay/round1_sweep.csv`; `src/kappa_round1_sweep.py`.

**Table A.8 — share of the UCB score contributed by κ·SD.** Mean per-molecule share for κ = 5, 10
and 50 on four populations: the whole validation screen and its enriched subset, and the whole prior
set and its enriched subset.

*Takeaway:* SD rises with the mean, so the bonus is nearly a rescaling — and least influential on
the enriched subsets, exactly where the hits are.

*Source:* design doc L306–320.

**Larger κ, on the `y` scale.** An earlier replay took κ ∈ {0, 5, 10, 20, 50}. Cumulative hits after
round 3, mean of two seeds: 14,529 (κ = 0), 14,488 (5), 14,332 (10), 13,424 (20), 7,758 (50). No κ
above 0 caught up. Its scores are on another scale, so its κ values do not compare with Table 4.3's. It was run without the cap of section 4.1.

**Figure A.4 — cumulative hits against round, one line per κ (`y` scale).** Both seeds drawn faintly
behind each mean, with the random-picking line and the pool's total for reference.

*Takeaway:* A large exploration bonus cost hits early and did not earn them back within three rounds.

*Source:* `4-2-mcdropout-minimol-ucb/5_2_three_round_replay/replay_cumulative_hits.png`, drawn by
`plot_replay_hits.py` over `finetune_minimol/outputs/kappa_replay/kappa*/seed*/round*/metrics.json`;
`src/kappa_replay.py`, jobs 12009144 and 12009145.

### The three-round pProp replay (cut from section 4.3)

Cut from the body because chapter 6's multi-round arms answer the same question with real rounds. Three rounds of 10,000 picks from the 230,887-molecule screen, true labels standing in for docking,
the surrogate refit from scratch each round on the 300k set plus every pick so far. Two seeds per κ,
κ = 0 against κ = 2, scored on pProp, without the cap. Each round takes 10,000 of the ~220,000 still
unpicked, about 4.5%, which is a shallow selection: Figure 4.1 shows the uncertainty term has little
room at that depth, so round 1 is a control and the refits are the question.

**Table 4.3 — cumulative true hits over three rounds, κ = 0 against κ = 2, both definitions, per
seed.** The screen holds 15,767 molecules at pProp ≥ 5 and 30,887 at ≥ 3.5; picking at random gives
about 2,049 of the former after three rounds.

| κ | seed | ≥ 5 r1 | ≥ 5 r2 | ≥ 5 r3 | ≥ 3.5 r1 | ≥ 3.5 r2 | ≥ 3.5 r3 |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 8,782 | 13,265 | 14,525 | 9,977 | 18,359 | 23,010 |
| 0 | 1 | 8,752 | 13,283 | 14,520 | 9,973 | 18,372 | 23,022 |
| 2 | 0 | 8,778 | 13,326 | **14,588** | 9,975 | 18,372 | **23,193** |
| 2 | 1 | 8,756 | 13,258 | **14,553** | 9,971 | 18,327 | **23,112** |

κ = 2 minus κ = 0, by round: at ≥ 5, seed 0 −4 / +61 / +63 and seed 1 +4 / −25 / +33; at ≥ 3.5,
seed 0 −2 / +13 / +183 and seed 1 −2 / −45 / +90.

*Takeaway:* The pattern is the one a payback from exploring would make. Before any refit the two are
level, as the shallow selection predicts; after two refits κ = 2 is ahead in both seeds on both
definitions. But round 2 is mixed, so the separation is not monotone and rests on one round.

*What it does not settle:* the gains are 0.3% and 0.6% of the hits already found, on two seeds, and
the replay ends near the ceiling — after round 3 greedy holds 92.1% of the screen's ≥ 5 molecules
and κ = 2 holds 92.4%. Only κ = 0 and 2 were run, so nothing is said about the κ = 3–4 region where
the static counts of Figure 4.1 peak. Evidence that retraining does not overturn κ = 2, not that
κ = 2 is best.

*Source:* `4-2-mcdropout-minimol-ucb/4-2-4-the-ucb-weight-kappa/5-replay-pprop/replay_pprop_table.py`
and the CSV beside it, over `finetune_minimol/outputs/kappa_replay_pprop/kappa{0,2}/seed{0,1}/
round*/metrics.json`; `src/kappa_replay.py --score-scale pprop`, jobs 12119639 and 12119971 (the
second resumed the first).

### The discarded `y`-scale K ladder (section 5.6)

**Table A.9 — validity at the end of training, κ × K.** κ {0, 5, 10, 50} × K {30, 100, 300, 1000},
seed 42, desalted, 5,000 steps, 100,000-molecule pool, stub oracle. Validity = valid/generated
pooled over training steps 4,901–5,000.

| κ | K = 30 | K = 100 | K = 300 | K = 1000 |
|---|---|---|---|---|
| 0 | 0.961 | 0.918 | 0.797 | 0.461 |
| 5 | 0.958 | 0.891 | 0.835 | 0.711 |
| 10 | 0.958 | 0.902 | 0.805 | 0.676 |
| 50 | 0.961 | 0.909 | 0.835 | 0.706 |

*Takeaway:* Validity falls with K at every κ and is flat across κ, bar one non-monotone κ = 0 arm at
K = 1000 that reads as a single-seed outlier.

**Note the definition:** section 7 of `MINIMOL_UCB_KLADDER_PLAN.md` quotes whole-run averages
instead; the end-of-training value is the one that describes generation.

*Source:* `outputs/ampc/k_ladder_minimol/kladder_minimol-ucb*-desalt_K*_s42_steps5000/
training_steps_round_0001.csv`; job 12034832 ran the K = 1000 rung.

**Figures A.5–A.12 — the eight ladder panels.** Validity and synthesizability at the end of training
against K; the duplicate rate of the final generation; the log-score distribution during training;
pool mean and SD against the scored prior sample; marginal acceptance as the pool fills; and
within-pool Tanimoto violins. Synthesizability moves the *opposite* way to validity because it is
measured among *valid* molecules: K makes the policy fail the filter more often while the survivors
are no harder to make.

*Takeaway:* The four κ curves lie on top of each other at every K on every panel, and flat duplicate
rates and acceptance rule out mode collapse.

*Source:* `thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb/6_1_y_scale_sixteen_arms/` —
`validity_at_5k_vs_K.png`, `synthesizability_at_5k_vs_K.png`, `duplicate_rate_vs_K.png`,
`reward_vs_K.png`, `pool_posterior_vs_K.png`, `marginal_accept_vs_pool_fill.png`,
`pool_max_sim_violin.png`, `pool_median_sim_violin.png`. Drawn by the eight scripts in
`thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-y/` with
`MINIMOL_FIG_OUT` set; see that folder's `README.md`.

**Table A.13 and Figure A.13 — the mean–SD relationship on both scales.** Log–log hexbin of SD
against mean over the same 100 passes on the same 83,811 prior molecules, one panel per scale, with
corr(mean, SD), the R² of log SD on log mean and the median SD/mean. Recorded because the two scales
look very different here (R² 0.977 on `y` against 0.524 on pProp) while behaving almost identically
in selection, which is worth knowing before the R² gap is read as a difference in information: most
of it is dynamic range, since `y`'s mean spans orders of magnitude. Conditioned on the mean, the
SD's relative spread is in fact slightly *larger* on `y` (IQR/median 0.150 against 0.136), and the
dispersion of SD/mean, which is what reorders `mean + κ*SD`, is near-identical (0.338 against
0.363).

*Takeaway:* A striking difference in the marginal relationship that does not become a difference in
the ranking.

*Source:* `thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb/4-2-4-the-ucb-weight-κ/
1-why-both-moments-on-pprop/` — `sd_vs_mean_both_scales.png` by `plot_sd_vs_mean.py`,
`spread_and_reordering.png` by `plot_spread_and_reordering.py`, screen rows in
`sd_vs_mean_screen.csv`.

**Table A.10 — a note the figures make visible: κ = 0 at K = 1000.** Validity and attempts to fill
the pool for that arm against κ 5/10/50 at the same K, flagged before it is read as a κ effect. A
y-scale seed-43 replicate would settle it directly.

*Takeaway:* A healthy arm with a poor validity rate; on the pProp scale the same gap is far smaller
and its sign is not even stable across seeds (Table 5.2).

**Table A.11 — claim / what was measured / verdict.** Two wrong explanations, both plausible and both
killed by measurement: that the y-scale mean already carries a hidden uncertainty bonus by Jensen
(measured, it leaves the ranking untouched and is *negatively* correlated with `SD_pProp`), and that
κ is inert (too strong — y-scale κ = 50 moved the top 1% by a quarter).

*Takeaway:* The κ = 0 arms were genuinely greedy, so the y-scale κ axis was *confounded* rather than
uncertainty being useless.

*Source:* `MINIMOL_UCB_KLADDER_PLAN.md` §7.1.
