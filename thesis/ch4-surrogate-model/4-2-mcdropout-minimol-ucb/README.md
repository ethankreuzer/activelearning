# Figures for the MiniMol UCB chapter

Generated 2026-12-03. Folder names are the subsection of
`activelearning/THESIS_MINIMOL_UCB_OUTLINE.md` each figure belongs to.

| folder | figure | drawn by |
|---|---|---|
| `2_1_training_set/` | `train_distribution.png` | `plot_train_distribution.py` |
| `2_2_target_and_the_map/` | `hit_rate_map.png` | `plot_hit_rate_map.py` |
| `5_2_three_round_replay/` | `replay_cumulative_hits.png` | `plot_replay_hits.py` |
| `6_1_y_scale_sixteen_arms/` | 8 ladder panels | `../../ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-y/plot_*.py` |
| `6_2_why_kappa_could_not_matter/` | `sd_vs_mean_both_scales.png` | `plot_sd_vs_mean.py` |
| `7_3_prior_rescoring/` | `invertible_branch.png` | `plot_invertible_branch.py` |
| `8_2_kappa_on_the_screen/` | `hits_vs_kappa.png` | `plot_hits_vs_kappa.py` |
| `9_2_pprop_what_K_costs/` | 8 ladder panels | `../../ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-pprop/plot_*.py` |
| `9_5_kappa_inert_generatively/` | `survival_curves_by_K.png`, `survival_curves_all_arms.png` | `plot_survival_curves.py` |
| `10_3_warp_not_offset/` | `det_vs_mc100.png` | `plot_det_vs_mc.py` |
| `9_3_sigma_collapse/` | no figure; table 9.3 as CSV | `sigma_collapse.py` |

Seven of the ten folders hold their own script and are run in place. `9_3_sigma_collapse`
writes a CSV rather than a figure and reads the kappa replay, not the ladder arms, so it is
listed separately in its own README:

```bash
V=/home/mila/k/kreuzere/activelearning/.venv/bin/python
for d in 2_2_* 5_2_* 6_2_* 7_3_* 8_2_* 9_5_* 10_3_*; do (cd "$d" && $V plot_*.py); done
(cd 9_3_sigma_collapse && /home/mila/k/kreuzere/finetune_minimol/.venv/bin/python sigma_collapse.py)
```

`chapter_common.py` holds what more than one of them needs: the two repo roots, the hit-rate map,
the prior passes, and the screen predictions (which it checks are in screen order rather than
assuming it). Each script prints the numbers it plots, so a figure can be checked against the
outline's tables without opening it.

## The two ladder folders

Their drawing code is **not** here: those 16 panels come from the eight scripts in
`../../ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-y/` (y scale) and `../../ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-pprop/` (pProp scale),
with the output directory set by `MINIMOL_FIG_OUT`. Redraw everything with:

```bash
V=/home/mila/k/kreuzere/activelearning/.venv/bin/python
F=/home/mila/k/kreuzere/activelearning/thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb

cd ../../ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-y
for s in plot_*.py; do MINIMOL_FIG_OUT=$F/6_1_y_scale_sixteen_arms $V "$s"; done

cd ../../ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-pprop
for s in plot_*.py; do MINIMOL_FIG_OUT=$F/9_2_pprop_what_K_costs $V "$s"; done
```

| folder | outline subsection | arms drawn |
|---|---|---|
| `6_1_y_scale_sixteen_arms/` | 6.1, "Sixteen arms, and only one axis moved" | `outputs/ampc/k_ladder_minimol`, kappa 0/5/10/50 x K 30/100/300/1000, seed 42, desalted |
| `9_2_pprop_what_K_costs/` | 9.2, "What K costs" | `outputs/ampc/k_ladder_minimol_pprop`, kappa 0/2 x K 30/100/300/1000, seed 42, desalted |

Both folders hold the same eight filenames, one per script:

| file | what it shows |
|---|---|
| `validity_at_5k_vs_K.png` | valid / generated, pooled over training steps 4,901-5,000 |
| `synthesizability_at_5k_vs_K.png` | synthesizable / **valid** over the same window (not / generated) |
| `duplicate_rate_vs_K.png` | duplicate rate of the final 100,000-molecule generation |
| `reward_vs_K.png` | min, median and max log score during training, floor-clipped |
| `pool_posterior_vs_K.png` | predicted affinity against predicted uncertainty, pool vs the scored prior sample |
| `marginal_accept_vs_pool_fill.png` | marginal acceptance rate as the pool fills, one panel per (K, kappa) |
| `pool_max_sim_violin.png` | within-pool maximum Tanimoto, 2x2 by K, one violin per kappa |
| `pool_median_sim_violin.png` | within-pool median Tanimoto, same layout |

**One fix was needed before these could be drawn.** `../../ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-y/arms.py` built its
arm names without the `-desalt` suffix, so it resolved to the abandoned reject-only arms -- two of
which hold 300 training steps rather than 5,000 -- instead of the 16 complete ones. Three scripts
crashed on the short arms and the rest would have drawn the wrong data silently. `SURR` now carries
the suffix; the pProp module already did.

Seeds are ragged by design (`arms.py::seeds_for`): every arm here is seed 42 only, so each line
carries one marker per K. Count the markers before reading a mean line.
