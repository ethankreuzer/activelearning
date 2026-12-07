# Final GP surrogates for the 10-round active learning experiment

Written 2026-11-29 against commit `f022d61` (branch `exact-dkl-top-n`).
This file is the reference for the two surrogates: **ExactGP** and **ELBO**. If another
document or comment in the repo disagrees with it about these two models, follow this file.

## 0. The two models

| | ExactGP | ELBO |
|---|---|---|
| Run behind the thesis figures (n = 20,000) | `outputs/ampc/exact_gp_sweep/n20000_on_pinned` | `outputs/ampc/variational_gp_sweep/n20000_elbo_on_s10000` |
| Class in the AL loop | `SubsetFixedFeatureGPSurrogate` | `VariationalGPSurrogate` |
| Ready AL config in the repo | yes: `config/ampc/subset_fixed_gp.yaml` | **no**, see section 4 |
| `sampler.reward_calibration.k` | 250 | 300 |

The figures are in `thesis/ch4-surrogate-model/4-1-gaussian-process/`. Their scripts read the two run
directories above. `outputs/` is gitignored.

The AL loop **refits each GP from scratch every round**. It does not load either figure run's
`surrogate_state.pt`. Do not set `state_path`.

## 1. Shared by both models

| Setting | Value |
|---|---|
| Task | single-fidelity, single-output GP regression on `y` |
| Features | frozen fine-tuned MiniMol AmpC encoder, 512 float32 features from SMILES; nothing in the encoder is trained |
| Encoder checkpoint | `minimol_ampc_encoder/model/final.pt` |
| Initial data | `data/ampc_svgpscale_20000.csv` (20,000 rows; columns `SMILE`, `y`, `fidelity`) |
| Input scaling | each feature min-max scaled to [0, 1] with the range of the current fit's training rows |
| Target scaling | `z = (y - ybar) / s` from the current fit's training rows (`s` = sample standard deviation) |
| Kernel | `ScaleKernel(MaternKernel(nu=2.5))` |
| Lengthscale | **one**, shared by all 512 features (`ard: false`) |
| Other kernel terms | **none**: no `ConstantKernel`, nothing added or multiplied |
| Mean | constant, **fixed, never learned**: `0.0042864189360438442` in original y units; inside the model `(0.0042864189360438442 - ybar) / s`, recomputed at each fit |
| Lengthscale prior | **on**: `LogNormal(loc = sqrt(2) + 0.5*ln(512) = 4.533376, scale = sqrt(3) = 1.732051)` |
| Lengthscale floor / start | > 0.025 / prior mode 4.633793 |
| Noise | one Gaussian noise variance for all molecules |
| Noise prior | `LogNormal(loc = -4, scale = 1)` on the variance, standardized target scale |
| Noise floor / start | > 1e-4 / 0.006738; no extra `noise_std_floor` or `noise_floor` |
| Output scale prior | **none** (constraint: > 0) |
| Precision / seed | float32 / 42 |

Kernel, with `r = ||x - x'|| / lengthscale` on the scaled features:

    k(x, x') = outputscale * (1 + sqrt(5) r + 5 r^2 / 3) * exp(-sqrt(5) r)

**One initial value differs between the models:** the output scale starts at **1.0** for
ExactGP and at **0.693147** (`softplus(0)`) for ELBO.

### 1.1 Why the target is `y` and not pProp (2026-12-03)

The encoder was fine-tuned to predict **pProp**, but both GPs regress on **`y`** (the hit rate,
`g(pProp)` from `ampc_hitrate_fits`) and GIBBON is computed on `y`. This is deliberate, and the
reason is **GIBBON**, not statistics.

GIBBON (`qLowerBoundMaxValueEntropy`, and the log-space variants in
`acquisition/botorch/log_space_gibbon.py`) assumes the quantity the GP models **is** the
objective: it needs `mu(x)` and `sigma(x)` of that objective, draws samples of its maximum, and
reduces a truncated-Gaussian entropy. Model pProp instead and GIBBON seeks **max pProp**, which
is the wrong target -- the hit-rate mapping deliberately peaks at pProp 6.32, because the
collaborating lab finds higher pProp tends to be docking artifacts. GIBBON has no way to learn
that the objective is `g(pProp)`, and the moments cannot simply be pushed through `g`:
`g(mu) != E[g(pProp)]`, and the delta-method spread `g'(mu) * sigma` collapses to ~0 exactly at
the peak. Making a pProp GP work with GIBBON would need either an MC information-gain estimator
or a monotone approximation of `g` inside the max-value sampling. **Since the acquisition stays
GIBBON, `y` is the coherent choice.**

What this note does *not* claim is that `y` is the better statistical choice. A Gaussian
likelihood on `y` is misspecified: `y` is bounded (max 0.6663), strongly right-skewed (on the
83,811-molecule prior set, p50 = 0.0029 against p99 = 0.118), and its error genuinely scales
with its value, because `y = g(pProp)` while the pProp error is roughly constant (median dropout
SD 0.171 across the 230,887-molecule labelled screen). pProp is therefore the scale on which a
standard GP's homoscedastic Gaussian likelihood actually holds. That cost is **untested rather
than refuted**; the 10-round ExactGP experiment found thousands of hits, so it is evidently
tolerable.

Two arguments against `y` that were considered and **withdrawn**:

- *"The `y` objective stops rewarding improvement past pProp 6.32."* True but negligible: only
  0.33% of the labelled screen exceeds 6.32 and 0.07% exceeds 7.0, where the penalty first
  passes 15%. The mapping is a broad plateau, above 90% of peak from pProp 5.5 to 6.9.
- *"The standard deviation is a near-multiple of the mean, so the acquisition degenerates."*
  That holds for `mean + kappa * SD` built by mapping each MC-dropout pass through `g` and then
  taking moments (see `MINIMOL_UCB_KLADDER_PLAN.md` section 7). It does **not** apply here: a
  GP's posterior SD on `y` is fitted from the kernel and likelihood, not pushed through `g`, and
  GIBBON is an information gain rather than `mean + kappa * SD`.

Consequence for comparing surrogates: the MiniMol arms use pProp-scale UCB mapped once through
`g`, so a GP-with-GIBBON against NN-with-UCB comparison confounds the surrogate with the
acquisition. Matching the acquisition -- a GP on pProp scored with the same pProp UCB -- would
be the clean comparison, and is the only route to a pProp GP that does not require new GIBBON
machinery.

## 2. ExactGP

BoTorch `SingleTaskGP`. Three learned hyperparameters: lengthscale, output scale, noise.

### 2.1 Surrogate settings

Use the `surrogate` block of `config/ampc/subset_fixed_gp.yaml` unchanged. The model settings are:

```yaml
type: SubsetFixedFeatureGPSurrogate
ard: false
kernel: matern
outputscale: true
lengthscale_prior: true
constant_kernel: false
prior_mean: 0.0042864189360438442
scale_inputs: true
standardize_outputs: true
accept_abnormal_lbfgsb: true
max_cholesky_size: 40000
# noise_std_floor: deliberately unset
```

### 2.2 Fit

- **Objective:** exact marginal log likelihood plus the lengthscale and noise log priors.
- **Optimizer:** BoTorch `fit_gpytorch_mll` (SciPy L-BFGS-B), default options.
- **`ABNORMAL` exits:** accepted as successful (`accept_abnormal_lbfgsb: true`).
- **Linear algebra:** float32 Cholesky for both fitting and prediction. Importing BoTorch 0.18.1
  turns off GPyTorch's fast solves, root decompositions and log probability. Checked on Mila with
  the 20,000-row GP. `max_cholesky_size` is therefore not what selects Cholesky, whatever the
  config comments say. The 40,000-row float32 versus float64 accuracy has **not** been measured.
- **Ignore** the `numerics` entry of `surrogate.get_resolved_settings()` in `f022d61`: it wrongly
  reports conjugate gradients and LOVE for predictions.

### 2.3 Training rows

- Archive of 40,000 rows or fewer: fit **all** rows.
- Above 40,000: `StratifiedFPS` picks 40,000 rows, with the `training_subset` block of the config
  (every row with `y >= 0.5247394203416823` kept; `top_band_edge: 0.4389967546609654`;
  `refresh_band_edges: true`; `quantiles: [50, 75, 90, 95, 99]`; `top_fraction: 0.05`;
  `band_fill: proportional`; `pool_multiple: [40, 40, 40, 15, 15, 15, 15]`; seed 42).
- Keep `dataset_mode=subset`, the job script's default.

### 2.4 Reference fit at n = 20,000 (results, not settings)

| Quantity | Value |
|---|---|
| lengthscale | 2.746298 |
| outputscale (standardized variance) | 0.183886 |
| noise (standardized variance) | 0.172583 (SD 0.052777 in y units) |
| ybar, s | 0.118663, 0.127041 |
| L-BFGS-B | converged, first attempt, 24 steps; fit 114 s |
| Validation RMSE / Pearson / NLL | 0.1013 / 0.825 / -0.484 |
| Validation coverage, ±1 SD / ±2 SD | 0.431 / 0.800 |

The figure run used the parent class `FixedFeatureGPSurrogate` with the same GP settings and
`max_cholesky_size: 30000`. It ran at commit `309f656`, clean tree.

## 3. ELBO

Sparse variational GP (`VariationalGPSurrogate`), trained with `gpytorch.mlls.VariationalELBO`.

### 3.1 Surrogate block

This is the figure run's model and training settings. Only the **encoder block** is changed, to
the one the AL loop uses (same checkpoint, but able to encode new molecules).

```yaml
surrogate:
  type: VariationalGPSurrogate
  encoder:
    type: FeatureStoreFixedEncoder
    store_path: cache/ampc/s3gfn_minimol_ampc_fingerprints.npy
    smiles_path: cache/ampc/s3gfn_minimol_ampc_fingerprints.smiles.txt
    inner:
      type: MiniMolAmpcSmilesFixedEncoder
      checkpoint_path: minimol_ampc_encoder/model/final.pt
      package_path: minimol_ampc_encoder
      device: cuda
      batch_size: 64
      cache_size: 4096
    extra_stores:
      - store_path: cache/ampc/exact_dkl_top_n/gp_molformer_set.npy
        smiles_path: cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt
      - store_path: cache/ampc/exact_dkl_top_n/ampc_val_screen_232k.npy
        smiles_path: cache/ampc/exact_dkl_top_n/ampc_val_screen_232k.smiles.txt
  training_params:
    epochs: 2000
    lr: 3.0e-3
    batch_size: 4096
    lr_schedule: cosine
    lr_min: 1.0e-4
    variational_objective: VariationalELBO
  num_inducing: 1024
  inducing_init: random
  inducing_init_seed: 0
  ard: false
  lengthscale_prior: true
  noise_prior: true
  scale_inputs: true
  standardize_outputs: true
  prior_mean: 0.0042864189360438442
```

Set **every** field. The schema defaults are a different model (`num_inducing: 64`, `ard: true`,
`lengthscale_prior: false`, `noise_prior: false`, `scale_inputs: false`, learned mean,
`epochs: 50`, `lr: 1e-3`, no minibatches, constant learning rate).

### 3.2 Model details set in code (`src/activelearning/surrogate/variational_gp.py`)

| Detail | Value |
|---|---|
| Variational strategy | `VariationalStrategy` with `CholeskyVariationalDistribution`, 1,024 points |
| Inducing locations | **learned**, 1,024 x 512, in the scaled feature space |
| Inducing start | random training rows drawn **with replacement** (`torch.randint`), scaled, plus `1e-3 * randn` |
| `inducing_init_seed` | **not used** with `inducing_init: random`; the draw uses the global torch random state |
| Lengthscale, noise, output scale constraints | softplus above 0.025, above 1e-4, and above 0 |
| Variational jitter | 1e-4 on the inducing covariance (GPyTorch float32 default) |
| Cholesky jitter | `gpytorch.settings.cholesky_jitter(1e-1)` around the **training** forward pass: the float32 base jitter, added only if a Cholesky fails. Outside training the base is 1e-6 |

Learned: inducing locations, variational mean, variational Cholesky covariance, lengthscale,
output scale and noise. The mean constant is frozen.

### 3.3 Fit

| Setting | Value |
|---|---|
| Objective | `VariationalELBO`, `beta = 1`, `num_data = n`. GPyTorch maximizes the batch-average expected log likelihood, minus `KL / n`, plus (lengthscale and noise log priors) `/ n` |
| Optimizer | Adam, PyTorch defaults apart from `lr` |
| Minibatch | 4,096; reshuffled each epoch; the last short batch is used |
| Batch order | CPU generator seeded with `runtime.seed` (42) at each fit |
| Learning rate | cosine from 3e-3 to 1e-4 over **all** optimizer steps of that fit, stepped per batch |
| Gradient clipping | global norm 1.0 |
| Early stopping | none |
| Warm start between rounds | none |

### 3.4 Training length: 2,000 epochs every round (decided 2026-11-29)

**Keep `epochs: 2000`. The step count grows with the data. This is intended.**

    steps = 2000 * ceil(n / 4096)

The figure model's "10,000 steps" is this rule at n = 20,000. The table assumes about 4,600 new
molecules per round (5,000 docks, about 8% failing). The real `n` will differ.

| AL fit | approx. n | steps |
|---|---|---|
| 1 | 20,000 | 10,000 |
| 2 | 24,600 | 14,000 |
| 3 | 29,200 | 16,000 |
| 4 | 33,800 | 18,000 |
| 5 | 38,400 | 20,000 |
| 6 | 43,000 | 22,000 |
| 7 | 47,600 | 24,000 |
| 8 | 52,200 | 26,000 |
| 9 | 56,800 | 28,000 |
| 10 | 61,400 | 30,000 |

Evidence and its limit:

- At n = 20,000, Validation NLL / RMSE were -0.804 / 0.0925 at 5,000 steps, -0.795 / 0.0927
  at 7,500 and -0.791 / 0.0928 at 10,000: essentially flat.
- At about 5,000 steps, larger sweep sets (100,000 and 300,000) had worse NLL and coverage and
  were still improving with more steps.
- **No run above about 10,000 steps was found in the isotropic, prior-on ELBO sweep.**
  Fits 2 to 10 are untested extrapolation. A 32,000-step check at n = 20,000 was proposed and
  deliberately skipped. Watch the held-out metrics each round.

### 3.5 Training rows

ELBO fits the **whole archive** every round. It has no `training_subset` and no 40,000 cap.
After the archive passes 40,000 rows, ELBO and ExactGP no longer fit on the same rows.

### 3.6 Reference fit at n = 20,000 (results, not settings)

| Quantity | Value |
|---|---|
| lengthscale | 6.784780 |
| outputscale (standardized variance) | 0.281142 |
| noise (standardized variance) | 0.243150 (SD 0.062644 in y units) |
| ybar, s | 0.118663, 0.127041 |
| fit time | 194 s |
| Validation RMSE / Pearson / NLL | 0.0928 / 0.850 / -0.791 |
| Validation coverage, ±1 SD / ±2 SD | 0.537 / 0.881 |

The figure run is stamped commit `68d0531` with a **dirty** tree. `variational_gp.py` and
`objectives.py` show no difference between that commit and `f022d61`; the uncommitted changes at
run time were not checked.

**Refits will not reproduce these numbers exactly.** The sweep script reset the global seed
immediately before its fit. The AL loop seeds once at startup, so the inducing-point draw can
differ.

## 4. Before launching ELBO

1. **There is no ready AL config.** Build one from `config/ampc/subset_fixed_gp.yaml`:
   replace the whole `surrogate` node with section 3.1 (so no ExactGP-only key such as
   `training_subset`, `subset_dir`, `kernel` or `max_cholesky_size` remains) and set
   `sampler.reward_calibration.k: 300`. A config built this way passed `process_arguments`
   validation on Mila. **It has not been run through the AL loop.**
2. **Do not use `config/ampc/reward_shape_variational20k.yaml` for the AL run.** It sets
   `state_path`, which restores the 20,000-row fit instead of refitting.
3. `jobs/single_fidelity_al_nibi.sh` hardcodes `subset_fixed_gp.yaml`, and its description of the
   run is for ExactGP. It needs to point at the ELBO config. Do not pass `dataset_mode=full`.
4. **Per-round GP checkpoints:** ExactGP writes its training rows, state and features through
   `subset_dir`. `VariationalGPSurrogate` has no such setting, and no per-round ELBO save was
   found in the loop or run writer. Decide whether you need one before launch.
5. **GPU memory and fit time** for ELBO inside the full loop have not been measured.

## 5. Files and versions

These files are gitignored. Check that each exists on Nibi and compare the SHA-256.

| File | SHA-256 |
|---|---|
| `data/ampc_svgpscale_20000.csv` | `10a7e4ba9f7480bd93164825abc3a6ef8be5116b132bb2f6040582e19efb98e9` |
| `minimol_ampc_encoder/model/final.pt` | `46350efdf05912d725427133a2a21d2ac4930dbb64719eae1b304b33228207cd` |
| `cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt` | `781cf4a780da17bd961392eac1e3ec1f348a2ea13c381a3151f260f08258011c` |
| `cache/ampc/exact_dkl_top_n/ampc_val_screen_232k.smiles.txt` | `4c4001c50e5d13edc793098eecce6b35801b556cb2121099da59424bf70b30b5` |

The last file was missing on Mila on 2026-11-29 and a run crashed without it. It was regenerated
with `scripts/write_prior_smiles.py` from `data/ampc_val_screen_232k_labelled.csv`; row count and
ordered hash matched the feature store's manifest. The matching `.npy` feature stores and their
`.json` manifests, plus the 10M store and its SMILES list, are also required.

Versions recorded by both figure runs: **botorch 0.18.1, gpytorch 1.15.2,
linear_operator 0.6.1, torch 2.5.1.** Match these. Several defaults above come from the libraries.

## 6. Outside the GP definition

The acquisition, sampler, selector, oracle and budget come from
`config/ampc/subset_fixed_gp.yaml` for both models, apart from `reward_calibration.k`
(250 ExactGP, 300 ELBO; floor percentile 5). Beta and the floor are re-derived every round.
That config's budget values are a two-round test: pass the real run name, rounds and docks per
round at submission. The figure runs' acquisition settings (chunk size, support cap) were for
offline scoring and are not part of the AL setup.
