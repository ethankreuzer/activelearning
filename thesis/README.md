# Thesis working directory

The layout mirrors the chapter structure of `~/thesis/gabaritmem.tex`. Directory
numbers are the **.tex** numbers (Introduction 1, Background 2, Datasets 3,
Surrogate Model 4, Single-Fidelity Active Learning 5). Figure *filenames* keep
their older `fig3_*` numbering and are unchanged, as are the
`figures/ch3-surrogate-models/...` paths baked into the `.tex`
`\includegraphics` calls.

| Directory | `.tex` section |
|---|---|
| `ch4-surrogate-model/` | ch. 4 Surrogate Model |
| `ch4-surrogate-model/4-1-gaussian-process/` | 4.1 Gaussian Process |
| `  4-1-1-finetuned-embeddings/` | 4.1.1 Finetuned embeddings *(empty; source is `finetune_minimol/`)* |
| `  4-1-2-gp-modeling-decisions/` | 4.1.2 GP modeling decisions *(empty; text only)* |
| `  4-1-3-fit-comparison/` | 4.1.3 Fit comparison |
| `  4-1-4-variance-and-uncertainty/` | 4.1.4 Variance and uncertainty calibration |
| `  4-1-5-log-gibbon-distribution/` | 4.1.5 Ensuing log GIBBON distribution |
| `  4-1-6-justifying-configurations/` | 4.1.6 Justifying the configurations |
| `ch4-surrogate-model/4-2-mcdropout-minimol-ucb/` | 4.2 MC-dropout MiniMol UCB surrogate |
| `ch5-calibrating-the-generator/` | ch. 5 Calibrating the Generator (`common.py`: paths and style shared by the S3-GFN figures) |
| `  5-1-reward-scale/` | 5.1 Reward scale: beta and the floor from K *(empty)* |
| `  5-2-first-ladders/` | 5.2 First ladders: `plot_validity_vs_K.py` reads the arms on disk itself (all four surrogates, "." allowed) |
| `  5-3-salts/` | 5.3 The policy avoids its reward by writing salts |
| `  5-4-training-objective/` | 5.4: `5-4-1-rtb-against-vargrad/`, `5-4-2-unfinished-and-log-z/` |
| `  5-5-k-neural-network/5-5-1-deterministic-minimol/` | 5.5 Selecting K for the neural network (one decision, taken on the deterministic arm, K = 1000, held over to the MC-dropout network; `docked-k-probe/` holds the docked K = 300 vs 1000 survival figure). Deterministic arm, "." blocked (VarGrad scripts, `arms.py` and `make_all.sh` here; `rtb/` holds the RTB figures, K = 300, 500, 1000) |
| `  5-5-k-neural-network/5-5-2-minimol-ucb/` | 5.5.2 UCB arm: `ladder/` (pProp-scale arms), `kappa-inert-generatively/` |
| `  5-6-gaussian-process-arms/5-6-3-k-ladder/` | 5.6.3 GP K ladders: `rtb/` (corrected sampler), `vargrad-before/` (earlier reference, with `K_selection.md`); 5.6.1 and 5.6.2 *(empty)* |
| `  5-7-limitations/`, `5-8-arms-carried-into-al/` | *(empty)* |
| `  appendix/gap-vargrad-vs-target-unused/` | the VarGrad-against-target figure that was dropped from 5.4 |
| `  appendix/minimol-y-scale-ladder/` | the discarded y-scale ladder (its PNGs are in `ch4-.../6_1_y_scale_sixteen_arms/`) |
| `ch6-single-fidelity-active-learning/` | ch. 6 Single-Fidelity Active Learning: `6-1-hit-results/`, `6-2-training-dynamics/` *(empty)* |
| `archive/` | superseded figure sets and chapter drafts, kept for reference |

## Notes

- `ch4-surrogate-model/make_chapter_figures.py` generated the **archived**
  figure sets, but it is retained at the chapter root because every
  `4-1-gaussian-process/make_section_*.py` does
  `import make_chapter_figures as old` from `HERE.parent` for its constants and
  matplotlib theme. Do not move or archive it.
- The `make_section_*.py` scripts resolve the repo root as `HERE.parents[2]`.
  The new tree keeps them at the same depth as the old
  `surrogate_models/restructured/`, so that still points at `activelearning/`.
- `4-2-mcdropout-minimol-ucb/` keeps its own internal numbering (`2_1_`, `6_1_`,
  `9_3_`, ...), which follows `THESIS_MINIMOL_UCB_OUTLINE.md` rather than the
  `.tex` — the `.tex` gives section 4.2 no subsections.
- Every ladder family's `arms.py` holds absolute paths to `outputs/`, so a folder can move without breaking it;
  the plot scripts import `arms` from their own folder and write next to themselves
  (`MINIMOL_FIG_OUT` overrides this). `ch5-calibrating-the-generator/common.py` is imported by the scripts in
  5-3 and 5-4.
