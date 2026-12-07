# Plan: K ladder with the MC-dropout MiniMol UCB surrogate

Written 2026-12-02. Implemented and smoke-tested; ladder not launched. Surrogate decisions and their evidence:
`~/finetune_minimol/MC_DROPOUT_MINIMOL.md`.

**Thesis outline: `THESIS_MINIMOL_UCB_OUTLINE.md`** (written 2026-12-03) -- twelve sections from
the data to the three carried-forward arms, with every table and figure mapped to the file its
numbers come from. Read it as the index to this document and to `MC_DROPOUT_MINIMOL.md`.

## 0. Hard requirement: nothing is lost, every figure can be redrawn

Every figure in `thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/gp-arms/` must be reproducible for this
surrogate from files on disk. Each MiniMol arm writes the same files, names and columns as the GP
arms. **No full ladder is launched until a smoke arm has passed section 5.**

| figure | needs |
|---|---|
| `reward_vs_K` | `training_steps_round_0001.csv` |
| `validity_at_5k_vs_K` | `training_steps_round_0001.csv` |
| `synthesizability_at_5k_vs_K` | `training_steps_round_0001.csv` |
| `duplicate_rate_vs_K` | `generation_summary_round_0001.json` |
| `marginal_accept_vs_pool_fill` | **the Slurm log** (`arm kladder_...` header, `Final candidate batch` lines), `generated_pool_round_0001.csv` |
| `pool_posterior_vs_K` | `artifacts/acquisition/general/round_0001/scored_samples.csv`, the scored prior set |
| `pool_max_sim_violin`, `pool_median_sim_violin` | `pool_diversity_round_0001.npz` (`scripts/pool_diversity.py`, run afterwards) |

`K_selection.md` also uses the scored prior set (uncertainty CV, p99/p1, correlations of mean
and SD with the score). `pool_train_similarity_round_0001.npz` is written too: run it against
the 300k training set, and against the 20k set for comparison with the GP arms.

Also kept per arm, as the GP arms do: `arm_params.json` (plus kappa, T, checkpoint hash),
`arm_description.txt`, `training_samples_round_0001.csv.gz`, `rejects_round_0001.csv`,
`run_manifest.json`, `run_summary.json`, `round_history.jsonl`, `stage_history.jsonl`,
`experiment_log.csv`, the W&B directory.

Added for this surrogate:
- **All 100 passes for the final pool** (`pool_samples_round_0001.npy`, `[100, N]`, about 40 MB),
  so any kappa can be recomputed.
- **All 100 passes for the prior set**, per checkpoint.
- **A copy of the Slurm log in the arm folder**, written on any exit.
- Outputs go to `outputs/ampc/k_ladder_minimol/`, so no GP arm can be overwritten. An arm with an
  existing pool is never rerun in place.

## 1. Fixed settings

- Surrogate: stage 2 config `e7b59f31` (trunk dropout 0.05, head 0.2), restored, not refitted.
- Acquisition: `mean_y + kappa * SD_y`, each pass mapped from pProp to `y` first, raw SD.
  kappa = 0, 5, 10, 50.
- Reward: `power` transform (log UCB), beta from K on the prior set, floor = its 5th percentile.
- T = 50 for the training reward and for calibrating beta; T = 100 for the final pool.
- Scoring: 10 copies + clone, full precision.
- Ladder: K = 30, 100, 300 for every kappa (12 arms, seed 42); K = 1000 only where K = 300 is
  healthy; a second seed only at each kappa's likely K and its neighbour.
- **Set both `runtime.seed` and `sampler.seed`** to the arm's seed. The GP job set only
  `runtime.seed`, so all its arms trained with sampler seed 42. The first MiniMol arms use 42,
  as the GP arms effectively did; replicates at the chosen K use 43. The smoke arm checks
  `effective_config.sampler.seed` in `run_manifest.json`.
- Everything else as in `jobs/k_ladder_mila.sh`: 5,000 steps, 100,000-molecule pool, vargrad,
  SA threshold 4, 500,000-attempt cap, stub oracle, same prior model.

## 2. Code (new branch off `exact-dkl-top-n`)

1. `surrogate/mc_dropout_minimol.py`: loads the checkpoint, returns mean and SD on `y`.
   Not a BoTorch model.
2. `acquisition/mc_ucb.py`: UCB from those, with `log_score`. Own class, so kappa is the plain
   weight (the existing `UpperConfidenceBound` wraps BoTorch's).
3. `predict_pool` support, so `scored_samples.csv` gets `gp_mean` and `gp_std`. The pool is
   scored **once**: `acquisition_score = gp_mean + kappa * gp_std` must hold exactly, from the
   same 100 passes that are saved. A second dropout draw would break this.
4. A script writing `eval/gp_molformer_set.csv` per kappa (`SMILES, mean, std_latent, std_total,
   score_ucb_value, score_ucb_log`), read by `scripts/k_ladder_params.py --column score_ucb_log`.
5. Config and `jobs/k_ladder_minimol_mila.sh`, copied from the GP job.

## 3. Parity before anything else

The checkpoint was trained with minimol 1.3.4 and torch 2.6.0; this repo has minimol 1.3.5 and
torch 2.5.1.
- Dropout off: predictions match `finetune_minimol` on the same molecules to numerical noise.
- Dropout on: means and SDs differ no more than between two runs of the same code.
- The checkpoint loads strictly. All 38 dropout modules are live, at the trained rates.
- Feature and graph construction give identical graphs.

If parity fails, stop and decide how to pin versions.

**Result (2026-12-02, job 12019203): PASS.** `scripts/minimol_ucb_parity.py`, 1,000 screen and
1,000 prior molecules, A100, `outputs/ampc/minimol_ucb_parity/parity.json`. Graphs identical
(checked on every 10th molecule), same 38 live dropout modules at the same rates, dropout-off
pProp within 2.4e-6, MC mean (`T` = 100) mean difference 1.1e-7, SD ratio 1.0. Runs in separate
processes drew the same dropout masks, so the MC comparison is near-exact rather than
statistical. Not covered: the mapping from pProp to `y`.
**The surrogate must use the repo's float16 workaround** (`_graphium_float32_compatibility` and
`_minimol_molecule_transform`); without it this repo's scipy 1.17 fails (job 12019024). The
`float16` is only graphium's adjacency matrix during featurization; the workaround builds it in
`float32`. The model runs in full precision, no mixed precision. The smoke arm confirms it.

**Steps 2.1 and 2.2 built and checked (2026-12-02, job 12019524): PASS.**
`applications/molecules/mc_dropout_minimol.py`, `acquisition/mc_ucb.py`, configs
`MCDropoutMiniMolSurrogate` and `MCDropoutUCB`, `tests/acquisition/test_mc_ucb.py`,
`scripts/minimol_ucb_surrogate_check.py` (`outputs/ampc/minimol_ucb_parity/surrogate_check.json`).
pProp-to-`y` mapping identical to `finetune_minimol`; dropout-off within 3e-5 pProp, also inside
bf16 autocast; MC mean and SD on `y` differ from the reference as much as two surrogate seeds do;
UCB identity exact for kappa 0, 5, 10, 50. Through the repo's own featurization: 227 molecules/s
for training scoring (`T` = 50, batch 64) and 149 molecules/s for pool scoring (`T` = 100).
Two earlier runs (12019453, 12019498) failed because loading MiniMol reseeds torch and numpy
(`graphium/trainer/predictor.py`); the surrogate now restores the generators after loading.
Still to do from section 2: the prior-set eval CSV (with the `noise_std` fit), config, job
script and the saved outputs.

**Random import failures on Mila nodes** ("cannot open shared object file", seen in
`finetune_minimol` logs for scipy, rdkit, boost and pydantic libraries; cause not confirmed) are
a separate problem. The job script first runs the arm's imports, retrying a few times, and
starts the arm only once they succeed, logging each failure with the host name.

## 4. Figures

Copy the scripts into `thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-y/`. Change only
`arms.py` (root, prior CSVs, K and kappa lists, log lookup) and labels and colours: the four
kappas take the place of the three surrogates. The GP scripts and figures are not touched.

## 5. Smoke arm: the gate

One short arm (few training steps, small pool) through the real job script, then:
- every file in section 0 exists and its columns match a GP arm's;
- every figure script and both similarity scripts run on it;
- the UCB identity of 2.3 holds in `scored_samples.csv`;
- time per training step and per pool molecule is measured, and the ladder cost re-estimated.

**Result (2026-12-02, smoke arm job 12019899, kappa 10, K 100, 100 steps, 2,000-molecule pool):
PASS.** Prior set and noise fit: job 12019898, `noise_std` = 0.0715.
- Every file of a GP arm is present, plus the pool's 100 passes, the 300k similarity, the code and
  the Slurm log.
- In `scored_samples.csv`, `exp(score_ucb_log) = gp_mean + 10 * gp_std` (within 1e-15); mean and SD
  equal those of the saved passes; pool order matches; both seeds are 42 in `run_manifest.json`.
- Column names differ from the GP arms because this code is newer than theirs: `score_ucb_log`
  (unclipped) replaces `reward_input_score` / `acquisition_score` / `reward_*` / `acq_*`. The GP
  `reward_*` are batch statistics of `max(log score, floor)` (checked on one GP arm), which the
  copied reward figure recomputes from `training_samples` and the floor.
- All eight figure scripts in `thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-y/` run on it.
  The marginal-acceptance panel is empty only because a 2,000 pool has 7 progress lines and the
  smoothing needs 13; the log parses.
- `gp_total_std` is almost all the constant noise (dropout SD about 0.001 to 0.002 at the median),
  so that panel will say little.
- Timing: 1.05 s per training step. Estimate per full arm about 2.2 h (not yet measured on a
  full arm); 12 arms about 27 GPU-hours.

## 6. Open decisions

1. ~~Which checkpoint.~~ Decided 2026-12-02: stage 2 seed 0 for every arm
   (`outputs/surrogate_pprop_v1/stage2_v1/e7b59f31/seed0/final.pt` in `finetune_minimol`).
2. ~~`gp_total_std`.~~ Decided 2026-12-02: `sqrt(SD^2 + noise^2)` with **one constant noise
   value on `y`**, fitted once by Gaussian NLL (means and SDs held fixed) on the seed 0 model's
   saved `T` = 100 validation-screen passes, each mapped to `y`. Label it an approximation:
   errors on `y` grow with the prediction. It enters only that column, not UCB, the reward, beta
   or generation.
3. ~~Desalting.~~ Decided 2026-12-02: **reject** multi-fragment molecules in every arm
   (`desalt_largest_fragment: false`), as for ExactGP and ELBO. An arm whose validity falls
   mainly from these fragments could be rerun desalted, as a separately named arm.
   **Revised 2026-12-02: desalt** (`DESALT=1`, arms named `...-desalt_...`, W&B groups
   `k-ladder-minimol-ucb<k>-desalt`). In the reject-only kappa 0 arms (K = 100, 300) disconnected
   strings were about three quarters of invalid pool attempts, and the saved samples of them
   reduced to parents of which about 94% pass SA <= 4. All 12 arms resubmitted desalted (jobs
   12022311-12022322, after smoke job 12022310). Reject-only kappa 0 K = 100 and 300 are complete
   and kept; the other reject-only arms were cancelled. Validity and yield of desalted arms are not
   comparable with the reject-only GP arms without allowing for this.
4. ~~W&B.~~ Decided 2026-12-02: project `thesis-ampc-k-ladder`, one group per kappa:
   `k-ladder-minimol-ucb0`, `-ucb5`, `-ucb10`, `-ucb50`.

## 7. UCB moves to the pProp scale, and kappa is chosen on the labelled screen

Written 2026-12-03, after the 16 y-scale arms (12 desalted at K = 30/100/300, kappa 0/5/10/50,
plus the K = 1000 rung, job 12034832, four arms on one short-unkillable H100 node in 1:20:42).

### 7.1 Why the y-scale kappa axis could not work

The surrogate maps every pass through the hit-rate model `g` and takes the moments on `y`
(`mc_dropout_minimol.py`, lines 4-8). `g` is steeply convex where the data sits -- `d log y / d pProp`
is about 3.0 at pProp 1, 1.4 at 2, 0.8 at 3, and `g` turns over at pProp 6.32 -- so by the delta
method `SD_y = g'(pProp) * SD_pProp`, and with `g' ∝ y` in that region `SD_y ∝ y`.

Measured on the 83,811-molecule prior set from `prior/prior_samples_T100.npy`:

| | y scale | pProp scale (same passes, inverted through `g`) |
|---|---|---|
| corr(mean, SD) | 0.942 | 0.814 |
| R^2 of log SD on log mean | **0.977** | 0.524 |
| SD/mean median | 0.402 | 0.136 |

So on `y`, 98% of the log-variance of the SD is the prediction itself: `mean + kappa * SD` is
`mean * (1 + 0.4 kappa)`, a rescaling that the per-kappa beta recalibration then absorbs. That is
why the 12 arms differed only in K. Spearman against the pure-mean ranking was 0.996 / 0.993 /
0.990 at kappa 5 / 10 / 50.

Two claims made during this analysis were **wrong** and are recorded as such. First, Jensen:
`E[g(pProp)] / g(E[pProp])` is only 1.056 at the median (p99 1.54), leaves the ranking untouched
(Spearman 0.99991, top-1% overlap 0.993) and is *negatively* correlated with `SD_pProp` (-0.17),
so the y-scale mean carries no hidden uncertainty bonus and the kappa 0 arms were genuinely greedy.
Second, "kappa is inert" was too strong: y-scale kappa 50 did move the top 1% by 25%.

The inversion is sound: recovered y-scale moments reproduce `gp_molformer_set.csv` to 1e-16, and
no pass fell above `g`'s peak or below its floor (`g` is constant for pProp <= 0, so the
invertible branch is pProp in [0, 6.32]).

### 7.2 Why kappa is not chosen on the prior set

First attempt chose kappa by how much `mean + kappa * SD` changes the prior set's top 1%
(overlap 0.953 / 0.868 / 0.681 at kappa 1 / 3 / 10). **That criterion was rejected.** The prior
set is the step-0 policy distribution: its p99 is pProp ~2.5, below the 3.5 hit threshold, so it is
all bulk and contains none of the molecules the question is about. It also measures how much kappa
*changes* the selection, not whether the change is *better*.

K keeps its prior-set calibration, because K is by definition the reward ratio relative to the
step-0 distribution. Kappa does not.

### 7.3 Kappa on the 230,887-molecule labelled screen

`data/surrogate_v1/pprop/ampc_val_screen_232k_labelled.csv` merged on SMILES with
`predictions_screen.csv` of `stage2_v1/e7b59f31/{seed0,seed1}` (mean and variance of the saved
T = 100 raw-pProp passes). Rank by `mean + kappa * SD`, take the top 25,000, count true hits.
Validation: kappa 0 gives 8,838 hits @10k and 14,037 @25k at pProp >= 5 (base rate 6.88%, matching
the replay's "random finds about 6.8%"), against 8,767 and 13,948 in the 2026-12-01 replay's
round 1 -- the same measurement, reproduced.

| hits @25k, vs kappa 0 | kappa 1 | kappa 2 | kappa 3 | kappa 5 | kappa 10 |
|---|---|---|---|---|---|
| pProp >= 5, seed 0 | +0.42% | +0.77% | **+0.81%** | +0.28% | -2.7% |
| pProp >= 5, seed 1 | +0.52% | +0.82% | **+0.89%** | +0.41% | - |
| pProp >= 3.5, seed 0 | +0.33% | **+0.52%** | +0.29% | -1.17% | -5.9% |
| pProp >= 3.5, seed 1 | +0.44% | **+0.51%** | +0.23% | -1.27% | - |

**The pProp scale does not rescue kappa.** The best gain is under 1% and it is negative by
kappa 10. On the screen the SD is *more* mean-explained than on the prior set (R^2 0.735 against
0.524), and reordering is not improvement: kappa 10 reorders 20% of the top 10k and loses 5.3% of
the hits. Note also that among molecules with pProp >= 3.5 the mean's own Spearman against truth
is only 0.645, so there is little headroom for a correction term of any kind.

**Chosen: kappa = 2 (2026-12-03).** Both seeds agree that kappa 3 is best at pProp >= 5 and
kappa 2 at >= 3.5, so the ordering is a real threshold dependence, not noise -- but kappa 3's
margin over kappa 2 at >= 5 is 5-10 molecules out of ~14,100 (0.04-0.07%), while kappa 2's margin
at >= 3.5 is about 0.25 points. Kappa 2 is taken as the better of the two where the margin is
resolvable, and is never much worse. If the thesis settles on pProp >= 5 as the hit definition,
kappa 3 is the defensible pick instead; a third arm to separate them is not worth the GPU hours.

### 7.4 The six arms

Kappa and K are separable by construction -- beta is recalibrated to hold K whatever kappa does --
so the full 4 x 4 cross would spend most of its arms re-measuring a null effect that 7.3 has now
measured directly, with labels, on the set that matters. Instead:

| arms | why |
|---|---|
| kappa 0, K = 30 / 100 / 300 / 1000 | the deliverable: the K frontier in one scale. K is the only axis that moves (300 -> 1000 was the largest jump of the whole ladder, median predicted `y` +63%, top-1% fraction 6.9% -> 10.5%, while validity fell 0.83 -> 0.55). K = 30 anchors healthy validity, K = 1000 is where the trade-off bites. |
| kappa 2, K = 100 and 300 | closes the kappa question. 7.3 measures kappa as a *selection* rule on a fixed set; it cannot see that beta amplifies log-score differences, so a reordering inert under a flat reward might not be under a steep one. Two temperatures is the minimum to detect that interaction, and both have healthy validity (0.93, 0.83) -- K = 30's reward is too flat to show anything and K = 1000's validity collapse would confound it. |

The kappa 0 arms are re-run rather than inherited from the y-scale ladder: pProp kappa 0 is
`g(mean_pProp)` against the y scale's `E[g(pProp)]`, which agree to Spearman 0.99991, but beta and
the floor are re-derived from the new score column, so the reward is not identical and nothing is
inferred across scales.

### 7.5 Still to build before these arms can run

Not yet implemented as of 2026-12-03; the ladder stays gated behind section 5's smoke arm.

1. `acquisition/mc_ucb.py`: form the UCB on pProp (`mean_pProp + kappa * SD_pProp`) and map it
   through `g` **once**, so `log R` stays in hit-rate units and K keeps the same meaning as for the
   GP arms. The surrogate must expose pProp moments (`sample_pprop` exists) alongside `to_y`.
2. Re-score the prior set per kappa for beta and the floor. This needs **no GPU**: invert
   `prior/prior_samples_T100.npy` through `g`'s rising branch, or re-use `sample_pprop`.
3. A smoke arm, as section 5, including the UCB identity check in `scored_samples.csv` on the new
   column.
4. Outputs under a new root (`outputs/ampc/k_ladder_minimol_pprop/`) and W&B groups
   `k-ladder-minimol-pprop-ucb0` / `-ucb2`, so no y-scale arm can be overwritten.

**Built and run 2026-12-03.** `acquisition/mc_pprop_ucb.py` (`MCDropoutPPropUCB`),
`mc_dropout_minimol.py` now caching and saving the **pProp** passes with `y` derived per pass,
`scripts/minimol_pprop_ucb_prior.py` (CPU only; the inversion reproduces the y-scale moments to
1e-16), `jobs/k_ladder_minimol_pprop_mila.sh`, `jobs/k_ladder_minimol_pprop_h100_mila.sh`
(`ARMS="kappa:K:seed ..."`, four arms per short-unkillable allocation),
`tests/acquisition/test_mc_pprop_ucb.py`, figures in
`thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-pprop/`. Smoke arm job 12037527 passed the
section-5 gate: `exp(score_pprop_ucb_log) = g(mean_pProp + kappa * SD_pProp)` to 8e-17 against
the saved pProp passes. Arms: job 12037795 (kappa 0, K = 30/100/300/1000, four arms in 1:26:05
on one H100 node), job 12037796 (kappa 2, K = 100/300). Steady-state step time 1.05 s, so
5,000 steps is about 1.5 h; the 2.6 s mean of the smoke arm was warm-up (step 1 alone ~165 s).

## 8. Stop the ladder at K = 1000 and scale the pool instead (2026-12-03)

From the kappa 0 pProp arms. Counts out of each 100,000-molecule pool, on the T = 100 mean
predicted pProp, with the subset at >= 4 fingerprinted (Morgan r=2, 2048 bits):

| K | validity | yield | >= 3.5 | >= 4 | >= 5 | max mean | >= 4 median pairwise | >= 4 median NN | NN > 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| 30 | 0.956 | 0.962 | 304 | 48 | 5 | 5.42 | 0.189 | 0.387 | 0.0% |
| 100 | 0.887 | 0.878 | 440 | 95 | 6 | 5.57 | 0.176 | 0.431 | 0.0% |
| 300 | 0.837 | 0.830 | 632 | 126 | 5 | 5.41 | 0.173 | 0.472 | 1.6% |
| 1000 | 0.716 | 0.702 | 737 | 191 | 16 | 5.49 | 0.176 | 0.477 | 2.1% |

The prior set has 62 molecules >= 3.5 and **none** >= 5 out of 83,811 (max 4.57), so the policy
does reach where the prior never does, and >= 3.5 is enriched about 10x at K = 1000.

**K is not the lever to push further, for two reasons.**

1. **The quality ceiling is the surrogate's, not K's.** The maximum predicted pProp is flat
   across the whole ladder (5.42, 5.57, 5.41, 5.49) and >= 5.5 is 0 or 1 molecules everywhere.
   The model's maximum prediction over the entire 230,887-molecule labelled screen is 5.87
   against a true maximum of 9.23 -- it compresses the top hard. More K cannot break that.
2. **What K does buy -- count at predicted >= 4 -- is cheaper from pool size.** The >= 4 rate is
   a property of the trained policy's distribution (0.19% at K = 1000; duplicate rate ~4e-4), so
   **raise `sampler.n_samples` from 100,000 to e.g. 300,000 and draw ~3x as many**. No
   retraining: the policy is fixed by the time generation starts. A 300k pool at K = 1000 gives
   about 570 molecules at >= 4 at validity 0.72, where K = 3000 at 100k would give maybe 250-300
   at validity ~0.60. Costs: generation and T = 100 pool scoring scale linearly (~35 min of
   scoring instead of ~11), and at yield 0.70 a 300k pool needs ~430k attempts, so
   `max_generation_attempts` must go **above its current 500,000**.

Validity was *not* the reason to stop: the decline per decade of K is accelerating (-0.13, -0.10,
then -0.23 from K = 300 to 1000), which extrapolates to about 0.60 at K = 3000 -- survivable,
since filling a 100k pool within the attempt cap only needs yield above 0.20. The pProp arms are
also gentler than the y-scale ones at matched K (y-scale K = 1000 gave validity 0.555 and yield
0.491 against 0.716 and 0.702 here). If K = 3000 is run anyway, run it to document where the
frontier ends, not expecting a win.

**Caveats.** One seed (42). Lean on the >= 4 column, not >= 5: those counts (5, 6, 5, 16) carry
Poisson noise of +/-2 to +/-4, so the K = 300 -> 1000 jump there is not resolvable, while the
>= 4 jump (126 -> 191, +52%) probably is -- but a seed-43 replicate at K = 300 and 1000 is
needed before trusting it. The "~570 expected" figures use the predicted->true precision measured
on the labelled screen (predicted >= 4 is 74.5% truly >= 5, predicted >= 5 is 93.3%); those
molecules are screen molecules, not novel GFN output, so the precision is an upper bound.

---

## 9. What is carried forward to active learning: three arms (2026-12-03)

### 9.1 Kappa is settled at the carried-forward K, and it is inert

The six arms of 7.4 left kappa = 2 untested at K = 1000, because they were fixed before
section 8 concluded K = 1000. Job 12042085 closed that gap and also added kappa 2 at K = 30, so
the kappa 2 ladder is now complete at all four rungs. Counts out of each 100,000-molecule pool,
T = 100 mean predicted pProp, seed 42:

| kappa | K | >= 3.5 | >= 4 | >= 4.5 | >= 5 | max mean | median |
|---|---|---|---|---|---|---|---|
| 0 | 30 | 304 | 48 | 16 | 5 | 5.42 | 0.82 |
| 2 | 30 | 299 | 57 | 16 | 4 | 5.40 | 0.82 |
| 0 | 100 | 440 | 95 | 22 | 6 | 5.57 | 0.85 |
| 2 | 100 | 455 | 100 | 26 | 6 | 5.30 | 0.88 |
| 0 | 300 | 632 | 126 | 25 | 5 | 5.41 | 0.90 |
| 2 | 300 | 621 | 132 | 25 | 8 | 5.30 | 0.92 |
| 0 | 1000 | 737 | 191 | 47 | 16 | 5.49 | 0.93 |
| 2 | 1000 | 812 | 187 | 50 | 15 | 5.39 | 0.94 |

**Every difference is inside Poisson noise** (+/-14 at n ~ 190, +/-4 at n ~ 15), the maximum is
slightly *lower* under kappa = 2 at every K above 30, and the only visible movement is +75 at the
loosest cut of the K = 1000 pair. So on the pProp scale, with SD decorrelated from the mean,
kappa still does not move the generated pool -- matching 7.3, where the best kappa on the
labelled screen bought +0.8% hits @ 25k. **K is the only lever that moves counts; kappa is free
but inert in round 1.**

One consistent difference that is *not* noise, because it is a rate over the whole pool: kappa 2
holds 3-5 points more validity than kappa 0 at every K above 30 (validity over training steps
4,901-5,000: 0.954 / 0.863 / 0.802 / 0.641 at kappa 0 against 0.954 / 0.913 / 0.829 / 0.693 at
kappa 2, for K = 30 / 100 / 300 / 1000; generation yield follows the same pattern). The likely
cause is a slightly flatter reward after beta recalibration. It does not change any count, but it
means kappa 2 is marginally *beneficial* generatively rather than merely free. **Note also that
the validity column of section 8 is a whole-run average** (0.956 / 0.887 / 0.837 / 0.716), which
runs several points higher at large K than the end-of-training value quoted here; the
end-of-training value is the one that describes generation, and it is what
`plot_validity_at_5k_vs_K.py` plots.

### 9.2 One deterministic forward pass replaces the T = 100 mean

If kappa = 0 then only the mean reaches the reward, which raises whether MC sampling is needed
at all. Measured on the 230,887-molecule labelled screen, both seeds of config `e7b59f31`
(`finetune_minimol/src/deterministic_vs_mc.py`, job 12042383, `reports/deterministic_vs_mc/`).
Three scorers: `mc100` (mean of the stored 100 passes), `mc1` (one pass, dropout on), `det`
(one forward with the model in `eval()`, dropout off).

Mean of seeds 0 and 1, against true pProp:

| scorer | RMSE all | RMSE >= 3.5 | R2 all | R2 >= 3.5 | rho >= 3.5 | true >= 5 in top 25k |
|---|---|---|---|---|---|---|
| mc100 | 0.6539 | 1.1525 | 0.7941 | -1.3389 | 0.6424 | 14,006 |
| det | 0.6587 | 1.0241 | 0.7910 | -0.8470 | 0.6470 | 14,036 |
| mc1 | 0.677 | -- | -- | -- | 0.621 | 13,752 |

`det` agrees with `mc100` at Spearman **0.998** (top-1k overlap 0.87) and is marginally
*better* against ground truth on both seeds, at **12,600 mol/s against ~126 effective** for
T = 100 -- a 100x saving. `mc1` (dropout on, one draw) is the loser and was never in
contention: 59% top-1k overlap and ~250 fewer true hits.

**`det` is a warp of `mc100`, not an offset.** Mean `det - mc100` by band: -0.068 below 1,
+0.124 at 2-3, +0.223 at 3-4, +0.311 at 4-4.5, ~+0.39 above 5, and the warp's size tracks the
MC SD. Mechanism: each thinned sub-network is a weaker model and shrinks extreme predictions,
and averaging those does not undo the shrinkage, while the full network reaches the top freely.
Consequences, both of which must be handled rather than ignored:

- **Threshold counts are scorer-specific.** Predicted >= 5 on the screen goes 5,611 -> 9,850,
  with the sets *nested* (4,239 only-`det`, 0 only-`mc100`) -- the signature of a monotone warp.
  Every count in sections 7-8 is an `mc100` number.
- **beta does not transfer.** The warp changes the shape of the log-score distribution, not just
  its location, so **beta must be re-derived on the prior set per scorer**, and K = 1000 under
  `det` is not the same reward landscape as K = 1000 under `mc100`.

Literature, for the thesis: the dropout-off pass computes the normalised weighted *geometric*
mean of the thinned sub-networks (Baldi & Sadowski, NIPS 2013), exactly for linear and sigmoid
units and approximately in deep nets, while the T-pass average is the arithmetic mean and the
unbiased MC estimate of the variational predictive mean (Gal & Ghahramani, ICML 2016). The
empirical literature does **not** say MC averaging wins: Warde-Farley et al. (arXiv 1312.6197)
and Srivastava's thesis (section "Monte-Carlo model averaging vs. weight scaling") both find the
cheap rule a close surrogate. The measurement above is the same finding on this surrogate.

### 9.3 The three arms

The thesis question is **whether the SD in the UCB reward is beneficial once the surrogate
retrains**. kappa = 2 versus a deterministic pass differs in *two* ways at once -- the bonus and
the mean estimator -- so a two-arm comparison is confounded. Three arms, each adjacent pair
isolating one change:

| arm | inference | kappa | what the comparison answers |
|---|---|---|---|
| A | MC, T = 50 | 2 | treatment |
| B | MC, T = 50 | 0 | **A vs B: does the SD help?** Same estimator, bonus removed |
| C | deterministic, T = 1, dropout off | 0 | **B vs C: is MC averaging worth 50x?** Production candidate |

Same K (1000), same seeds, same everything else; **beta re-derived per arm** (per kappa as
always, and now per estimator too). Report hits per round.

**Why arm A is worth the compute, given the round-1 null.**

1. kappa ~ 2-3 was the *measured optimum* on the labelled screen (7.3), +0.8% hits @ 25k, with
   the direction reproduced on both seeds. Small, but it is the measured optimum, not a guess.
2. The stage 2 grid measured SD against |error| **at matched mu** at 0.105 for the chosen
   config (`finetune_minimol/reports/surrogate_stage2_dropout_grid.md`). That metric exists to
   show the SD carries information the mean does not, and it is non-zero. The signal is weak,
   but it is real.
3. **The across-rounds mechanism HAS been tested once, and kappa 0 still won** -- an earlier
   draft of this list claimed nothing had tested it, which was wrong. `kappa_replay.py` (jobs
   12009144/12009145) ran **three rounds with the surrogate refit from scratch each round** on
   the 300k set plus all picks so far, 10,000 picks per round, two seeds. Round-3 cumulative
   hits, mean of two seeds: **14,529** (kappa 0), 14,488 (5), 14,332 (10), 13,424 (20), 7,758
   (50). No kappa above 0 closed the gap, and the ordering after round 3 is the ordering after
   round 1, so the cost of exploring was never repaid.

   Four things that replay does not settle, and that arm A does:
   - It is **y-scale** UCB, where `SD_y` is 97.7% mean-explained (7.1), so its kappa axis carries
     the same defect this whole section exists to remove.
   - Its grid starts at **kappa 5**; kappa 2 was deliberately left out as a near-duplicate of 0,
     so the value 7.3 later selected was never run there.
   - It picks from a **fixed labelled pool** holding 15,767 hits in 230,887 molecules -- far
     richer than the ~17,000 in a 1.7B library -- so greedy has unusually little to miss.
   - kappa affects **selection only**: it never enters the reward the policy trains on, which is
     the one thing a GFlowNet arm changes.

   So the round-1 null is a floor, and the replay is a second, stronger null that is still
   confounded by scale and skips the chosen kappa.
4. kappa = 2 is free, and on validity slightly better than free: at K = 1000 the counts, maximum
   and median all match kappa = 0 while validity is 5 points higher (9.1), so the arm risks
   compute and nothing else.

**The counterweight to state alongside it.** On the in-vitro set, with tau refitted there, the
MC spread scored the same as a constant variance to within 0.002 -- under genuine distribution
shift the spread carried almost no information. That is the property kappa depends on in an AL
loop, where every round queries chemistry the surrogate has not seen. It is one small set
(1,521 molecules), so it is a warning rather than a refutation, but it is the most relevant
evidence on hand.

**One diagnostic to log per round**, so the outcome is interpretable either way: the mean SD on
the molecules just docked, before and after retraining. If the SD does not fall where labels
arrived, kappa cannot help in principle, and the arm has produced a mechanism rather than only
an outcome.

### 9.4 Consequences for the code if arm C is adopted

- A deterministic path in the `activelearning` MiniMol surrogate: `model.eval()`, one forward,
  no `copies`/T machinery, no tau. `deterministic_pass` in
  `finetune_minimol/src/deterministic_vs_mc.py` is the reference implementation, including the
  assertion that no `nn.Dropout` is left in training mode.
- beta re-derived on the prior set from deterministic scores (9.2).
- With kappa = 0 and no MC, **the acquisition is no longer UCB** -- it is the mapped posterior
  mean, and exploration comes from the GFlowNet temperature alone. Say so plainly rather than
  keeping the name.
- Dropout does not leave the thesis: it stays a training-time regulariser that *improves* the
  mean (the trunk-0 row is the worst-fitting row of the stage 2 grid, RMSE 0.674-0.682 against
  0.650-0.656), and the chosen 0.05 / 0.2 config costs only 0.004 RMSE against the
  best-fitting cell, so selecting on sigma was close to free.
- Dock-set selection loses the SD and becomes diversity-only, unless arm A wins.
