# GP multi-round active learning: the rerun

Written 2026-12-15. Supersedes the sampler and dock-selection decisions in
`MULTI_ROUND_AL_PLAN.md`; everything that document settles and this one does not
mention still holds (archive, training-subset selector, run shape, success
metrics).

## Why rerun at all

Two things changed since the 2-round test (job 24882282) that reach into every
round of the loop, not just one stage.

1. **Sampler.** The ladder in `thesis/.../gp-arms-rtb/` was rerun with the RTB
   loss and the fragment separator "." blocked. Both the loss and the K choice
   in `MULTI_ROUND_AL_PLAN.md` ("VarGrad, so `initial_log_z` never needs
   recalibration") are stale, and the per-surrogate K values that came out of
   the VarGrad ladder (ExactGP 250, ELBO 300, PLL 100) no longer hold.
2. **Dock selection and run shape.** The old loop docked the **top k by
   acquisition**, 5,000 a round. The
   MiniMol work replaced that with `DiverseStratifiedSelector` (70% diverse
   greedy at a 0.7 Tanimoto limit, 30% stratified random draws). Half of that
   carries over: top-k spends the whole budget on the most repetitive part of
   the pool, so the **diversity limit** is wanted here too. The stratified half
   does not -- see "Dock selection" below.

## Decided

### Sampler

- **K = 300 for all three surrogates** (ExactGP, ELBO, PLL), from the RTB
  ladder. For ExactGP this is the best arm outright and for ELBO the genuine
  knee; for PLL K = 1000 was slightly better and cost nothing, so K = 300 there
  is a **uniformity choice**, made so one K serves all three, and the write-up
  should say so rather than claim a knee.
- **Loss RTB**, **"." blocked**, as everywhere else now.
- `beta` and `initial_log_z` are **recomputed per surrogate**, never carried
  across: they are calibrated to that surrogate's own GIBBON scale.

### Dock selection

- **Diverse greedy only, no stratified part** (decided 2026-12-15):
  `DiverseStratifiedSelector` with `diverse_fraction: 1.0` and
  `similarity_limit: 0.7`, replacing `CostAwareSelector` top-k. Every round of
  all three GP runs uses this, so there is no selector change at the ExactGP
  phase boundary and **no band edges to choose**.
- **Why the GPs differ from the MiniMol run here.** The MiniMol reward is the
  surrogate's own prediction, so its ranking is monotone in predicted value and
  greedy labels only what the surrogate already likes; the stratified 30% was
  what made it label anything else. A GP's reward is GIBBON information gain,
  which is not monotone in predicted value -- rank correlation 0.47 on a fitted
  arm -- so greedy on information **already** reaches molecules the surrogate
  scores low, down to pool percentile 0.8 for ELBO
  (`analyze_dock_selection/band_edges.py`). Stratification buys the GPs what
  they already have.
- **What this gives up.** The docks are no longer uniform within a band, so hit
  rate against predicted value is still reportable but is **not an unbiased
  estimate** of a band's true hit rate. That per-band estimate was wanted for
  the GP chapter on its own, and this drops it.

### Seeds

- **One seed per arm for now** (decided 2026-12-15). The lower seed variance
  on the RTB, "."-blocked ladder is a single-round sampler result. It does not
  by itself show that the closed loop (docks, then refit, then sampler)
  stays stable across rounds, so revisit if the curves look noisy.

## What does NOT carry over from the MiniMol settings

One parameter of the MiniMol dock set is tied to MiniMol, and the other is now
moot because the GPs do not stratify.

### 1. Band edges -- NOT USED (kept for the record)

With `diverse_fraction: 1.0` there are no bands, so nothing below needs
deciding. It is kept because it is the measurement that argued for dropping
stratification, and because a later run that reinstates it needs these numbers.

The MiniMol bands are `band_edges: [1.0, 2.0, 3.0]` in **predicted pProp**. The
GPs predict AmpC `y` on the 0-1 scale, where a hit is `y >= 0.5`, so those
numbers are meaningless here. Worse, the three surrogates are calibrated very
differently from one another, so a single set of `y` edges will not serve all
three. Predicted-`y` over the 100k pool of the K = 300 seed-42 ladder arms:

| | median | p99 | max | median gp_std |
| --- | --- | --- | --- | --- |
| ExactGP | 0.147 | 0.472 | 0.545 | 0.032 |
| ELBO | 0.038 | 0.161 | 0.476 | 0.068 |
| PLL | 0.062 | 0.211 | 0.572 | 0.090 |

Fixed edges of, say, 0.1/0.2/0.3 would give ELBO almost nothing above the first
edge while splitting ExactGP sensibly.

**Measured, 2026-12-15** (`analyze_dock_selection/band_edges.py`, over the
K = 300 seed-42 RTB arms' 100k pools). Edges at each surrogate's own p50/p90/p99
are 0.147/0.362/0.472 for ExactGP, 0.038/0.084/0.161 for ELBO and
0.062/0.089/0.211 for PLL. The script also found **why stratification does not
fit a GIBBON run**: the selector bands only what lies below the diverse part's
lowest pick, and that cutoff sits at pool percentile 0.8 for ELBO and 32 for
PLL, so every band would be empty and the stratified docks would silently fall
through to `fill`, i.e. back to greedy. The proposal below was to cut each
surrogate's edges at quantiles of its OWN round-0 predicted-`y` over the pool,
then FREEZE them for every later round. Quantiles make the three comparable despite calibration; freezing
keeps rounds comparable, for the same reason `MULTI_ROUND_AL_PLAN.md` freezes
the training-subset band edges — recomputed edges would chase the enrichment
and round 5 would not be comparable to round 1. Suggested cuts: the pool's
50th, 90th and 99th percentiles, which puts the three bands at roughly
"typical", "good" and "near the diverse part's floor".

This is the one genuinely open parameter below. Fixed `y` edges per surrogate,
hand-picked from the table above, would also work and are easier to defend in
writing; quantiles are easier to automate across three surrogates.

### 2. Docks per round, and the run shape

Settled 2026-12-15. **The variational surrogates and ExactGP run differently**,
because only ExactGP has a dataset-size ceiling.

#### ELBO and PLL: 20,000 docks per round, 15 rounds

20,000 docks a round, all diverse greedy. Fifteen rounds, so the archive goes
20,000 -> about 320,000.

Variational GPs fit at that size, so **neither the dock count nor the round
count is capped by the surrogate here** -- the 25,000-row training-subset cap in
`MULTI_ROUND_AL_PLAN.md` is a property of the exact GP and does not apply. They
fit the whole archive each round.

Wall clock is handled by **parallel docking array jobs**, as in the MiniMol run,
not by shrinking the round: serially, 20,000 docks is about 8 h on 24 CPUs
(from the 2-round test's 1,000 docks in 25 min), which 15 rounds would put past
Nibi's 7-day job limit on its own.

All 20,000 docks go to diverse greedy.

#### ExactGP: 5,000 docks per round, 10 rounds, in two phases

ExactGP fits at **at most 40,000 rows**, and the archive starts at **20,000**,
so at 5,000 docks a round it reaches the ceiling after five rounds.

| | rounds | archive | dock selection | fit |
| --- | --- | --- | --- | --- |
| phase 1 | 1-5 | 20k -> 40k | diverse greedy only (`diverse_fraction: 1.0`) | whole archive |
| phase 2 | 6-10 | 40k+ | diverse greedy only, unchanged | 40k resample of the archive |

**The phase boundary now changes one thing**, the all-archive -> 40k-resample
fit, since the selector no longer changes with it. That is a cleaner boundary
than the two-at-once it was when phase 2 switched to stratified draws as well.
What remains accepted deliberately: the comparison of
interest is phase 2 against the phase-1 trend, not an isolated selector
ablation.

**40k converges.** Confirmed by earlier ExactGP experiments (user, 2026-12-15),
so the 40k ceiling stands. `MULTI_ROUND_AL_PLAN.md`'s 45,000-row fit did not
converge; that is above the ceiling.

#### Consequence for the write-up

ExactGP runs 10 rounds at 5,000 docks; ELBO and PLL run 15 at 20,000. The three
are therefore **not comparable arm for arm**, and the chapter has to read
per-surrogate enrichment trends rather than rank the surrogates against each
other. That is the price of ExactGP's ceiling, and it is worth saying plainly
rather than quietly plotting three curves on one axis.

**Note on `similarity_limit`.** Tanimoto 0.7 on Morgan fingerprints (radius 2,
2,048 bits): a candidate is skipped when it is at or above 0.7 similarity to one
already taken that round, with earlier rounds not compared. It was chosen for a
20k dock set, so it transfers directly to the ELBO and PLL rounds. For ExactGP's
5,000 out of a 100k pool the limit bites less often; leave it at 0.7 and check
the realised count in the first round's log ("Selected N molecule(s): M diverse
down to predicted value ..."). Now that the whole round is diverse greedy, this
limit is **the only thing standing between the GP runs and plain greedy**. If the
diverse part fills without ever hitting the limit, selection has degenerated to
greedy and the limit must come down. This is worth watching on ExactGP in
particular, whose pool collapses onto near-copies when it collapses at all.

## Work needed before launch

1. ~~**`predicted_value` on the GIBBON acquisition.**~~ **Done (2026-12-15).**
   `BoTorchAcquisitionBase.predicted_value()` returns the posterior mean for
   every candidate, chunked by `score_chunk_size`, so every BoTorch
   acquisition including `QLowerBoundMaxValueEntropy` now has it and the
   selector can be pointed at a GP run. `predicted_pprop` was renamed to
   `predicted_value` throughout, with no alias kept: the MiniMol acquisition's
   method, the selector's check, and the `predicted_value` column of
   `scored_samples.csv`, whose band names are now `band_<low>_to_<high>`
   rather than `pprop_...`. **Old MiniMol run artifacts keep the old column
   and band names**, so any analysis script reading both must handle the two.
   A real GIBBON fit gives rank correlation 0.47 between score and predicted
   value, which is why the score could not be banded by directly.
2. **Selector config in the GP run's YAML** — `type: DiverseStratifiedSelector`
   with `diverse_fraction: 1.0` and `similarity_limit: 0.7`, replacing
   `CostAware`. `band_edges` keeps its default and is never read.
3. **`beta` and `initial_log_z` per surrogate** at K = 300 under RTB, by the
   usual calibration from the surrogate's scored prior sample.

## Open

- **Which GPs get rerun.** All three as written here. If wall clock forces a
  cut, ExactGP and PLL are the sharper pair (most and least calibrated, and PLL
  is the one whose K choice was conceded to uniformity).
- **The in-round random control** (`MULTI_ROUND_AL_PLAN.md`, open item 2):
  whether some docks each round are drawn at random. Dropping the stratified
  part makes this **more** pressing, not less -- the runs now have no
  within-round baseline of any kind, and no unbiased per-band hit rate either.
  A uniform control is the only way left to say where the surrogate errs.
