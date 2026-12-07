## 4. From a prediction to a reward

**Purpose.** Define the acquisition and the reward, and state how the GFlowNet temperature is
calibrated so that one K means the same thing across surrogates.

### 4.1 Why UCB, and not the acquisitions the GP arms use

**Table 4.1 — acquisition / what it requires / why it was rejected here.**
*Purpose:* Justify UCB for a non-GP surrogate.
*Description:* GIBBON, qMES, EI, PI, posterior mean and UCB, each with the posterior object it
needs and the reason it does or does not transfer to an MC-dropout model.
*Source:* design doc §2 (L450); `src/activelearning/acquisition/` and the `LogSpace*` GIBBON
variants in `acquisition/botorch/log_space_gibbon.py`.
*Takeaway:* The information-theoretic acquisitions need a joint posterior and a max-value
distribution; MC dropout gives per-point moments only. UCB needs exactly two numbers per molecule
and produces a strictly positive score, which the `power` reward transform requires. The GP arms'
GIBBON tuning therefore carries no information about κ.

### 4.2 K, β and the floor

**Table 4.2 — the reward parameterisation, with a worked example.**
*Purpose:* Make K comparable across surrogates whose log-score scales differ by an order of
magnitude.
*Description:* `K = R(p99)/R(median) = exp(β(r_p99 − r_median))`, so `β = ln K / (r_p99 − r_median)`;
floor = the 5th percentile of the same distribution; one arm's actual β and floor
(`arm_params.json`), alongside the GP arms' β for the same K.
*Source:* `scripts/k_ladder_params.py`; `thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/gp-arms/K_selection.md`.
*Takeaway:* β has units of 1/nats and is meaningless across surrogates, while K is a reward ratio
and is not — which is the only reason a MiniMol ladder and a GP ladder can be read on the same
axis. The floor truncates the bottom of the log-score distribution and is a reward knob in its own
right. β is re-derived per arm, so changing κ *or* the scoring scale changes β even at fixed K.

### 4.3 The prior set is the calibration set, and what it looks like

**Table 4.3 — per-κ properties of the log-UCB score on the 83,811-molecule prior set.**
*Purpose:* Confirm the reward is well defined for every κ and quantify how much room β has to work
in.
*Description:* Minimum score and count of non-positive scores; log-score median, p99 and spread;
Spearman with the pure mean; top-1% overlap with greedy.
*Source:* `finetune_minimol/reports/prior_ucb/kappa_table.csv`, `reward_summary.csv`.
*Takeaway:* No score is negative for κ up to 50, so the `power` reward is valid throughout. The
log-score spread is only 3.2–3.7 nats against 42.9 for the ExactGP, so the same K implies a far
larger β here — the MiniMol reward is intrinsically flat and K has to do more work. Even at κ = 50
the top 1% still overlaps the greedy top 1% by 75%, the first sign that κ moves rankings far less
than its weight suggests.

**Figures 4.1–4.2 — `ucb_score_violins`, `reward_violins_K1000`.**
*Purpose:* Show how κ and K reshape the reward the policy actually sees.
*Source:* `finetune_minimol/reports/prior_ucb/ucb_score_violins.png`,
`reward_violins_K{100,250,1000}.png` (β and floor derived exactly as
`sampler/reward_calibration.py` does).
*Description:* Log-UCB score per κ on the prior set; reward and log-reward per κ at three K, whole
set against the enriched subset.
*Takeaway:* A larger κ compresses the reward gap between enriched molecules and the bulk, which is
the mechanism by which a large κ could hurt rather than help. K does the opposite. Seen together,
the two knobs pull against each other, which is why they are calibrated in the order κ then K.

**Conclusion.** The reward is `log R = β · max(log a(x), floor)` with `a` the UCB score, β set from
K on the prior set and the floor at that distribution's 5th percentile. K is the comparable
quantity across surrogates; β is not. The MiniMol log-score spread is an order of magnitude
narrower than the ExactGP's, so this surrogate needs a much steeper β for the same K — the fact
that makes the K ladder of sections 6 and 9 necessary rather than optional.

---

