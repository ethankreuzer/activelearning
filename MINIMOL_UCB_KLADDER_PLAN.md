# Plan: K ladder with the MC-dropout MiniMol UCB surrogate

Written 2026-12-02. Implemented and smoke-tested; ladder not launched. Surrogate decisions and their evidence:
`~/finetune_minimol/MC_DROPOUT_MINIMOL.md`.

## 0. Hard requirement: nothing is lost, every figure can be redrawn

Every figure in `thesis/sf_activelearning/4_1_beta_tuning/` must be reproducible for this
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

Copy the scripts into `thesis/sf_activelearning/4_1_beta_tuning_minimol/`. Change only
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
- All eight figure scripts in `thesis/sf_activelearning/4_1_beta_tuning_minimol/` run on it.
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
4. ~~W&B.~~ Decided 2026-12-02: project `thesis-ampc-k-ladder`, one group per kappa:
   `k-ladder-minimol-ucb0`, `-ucb5`, `-ucb10`, `-ucb50`.
