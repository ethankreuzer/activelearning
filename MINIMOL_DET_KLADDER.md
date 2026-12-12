# K ladder with the deterministic MiniMol surrogate

Written 2026-12-12. Stages 1, 2 and 4 are done; the `smart47` ladder (stage 5) was submitted the
same day with `jobs/k_ladder_minimol_det_4gpu.sh` on `short-unkillable`.

**Question.** Which K should S3-GFN train at with the surrogates from sweep `dndcgj8s`? The ladder
is run on one model and the K (never the beta) is carried to the other two.

| name | sweep run | config | role |
|---|---|---|---|
| `smart47` | smart-sweep-47 | `40cc41b5` | the ladder: K = 300, 500, 1000, seeds 42 and 43 |
| `decent53` | decent-sweep-53 | `8f3eaa2d` | one confirming arm at the chosen K |
| `unique55` | unique-sweep-55 | `0d532538` | one confirming arm at the chosen K |

**Same experiment as the GP ladder** (`jobs/k_ladder_mila.sh`): 5,000 steps, vargrad, power
transform, 100,000-molecule pool, 500,000-attempt cap, SA threshold 4, floor at the prior set's 5th
percentile, stub oracle, K = R(p99)/R(median) on the same 83,811 prior molecules. Differences:

- The score is `g(pProp)` from one dropout-off pass, not GIBBON. No uncertainty term.
- Desalting is on, as for the desalted PLL arms. ExactGP and ELBO rejected salts, so their validity
  is not directly comparable. `DESALT=0` matches them.
- Seeds 42 and 43 are real sampler seeds; every GP arm used sampler seed 42.

## Stages

`bash jobs/submit_minimol_det.sh <stage>` prints the sbatch commands; `SUBMIT=1` runs them.

1. `checkpoints`: the sweep kept no weights, so retrain all three. The log prints each retrained
   objective beside the sweep's; they should be close, not equal.
2. `prior`: scores the prior set for beta and the floor. Stops if the checkpoint does not reproduce
   its training-time predictions.
3. `python scripts/compare_det_reward_curves.py`: K fixes the reward only at p99. This shows whether
   the three models also agree above it.
4. `smoke`: one short arm. Check its files, `scored_samples.csv` and the step time.
5. `ladder`, then `thesis/ch5-.../5-1-beta-calibration-k-ladder/minimol-det/make_all.sh`.
   If validity is already poor at 300, add `KS="100"`.
6. `confirm <K>`: the other two models, seed 42.

## Figures

The eight of `gp-arms/`, under the same names, plus `reward_over_steps.png` (min, median and max
reward through training). `pool_posterior_vs_K` shows predicted y and pProp instead of the GP's
latent and total std, which are constant for a deterministic model.

## Checked so far

- The surrogate matches `finetune_minimol` to 5e-7 pProp on the same node (200 molecules, CPU).
- Against predictions made from **cached** graphs the gap is 0.002 median, 0.10 max. The cause is the
  Laplacian eigenvectors, which came out differently on the machine that built the cache; with the
  cached graphs the agreement is 3e-6. The earlier ladders had this too.
- Prior scoring ran on an older checkpoint. The ladder job was only taken as far as the start of policy
  training (the CPU session ran out of memory), so the full loop is unproven until the smoke arm.
