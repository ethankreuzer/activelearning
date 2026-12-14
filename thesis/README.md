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
| `ch5-single-fidelity-active-learning/` | ch. 5 Single-Fidelity Active Learning |
| `  5-1-beta-calibration-k-ladder/` | 5.1 Beta calibration: the K ladder |
| `  5-2-s3gfn-tuning/` | the salt shortcut, RTB against VarGrad, and log Z (`.tex` 5.3 and 5.4, "Calibrating the Generator") |
| `  5-3-hit-results/` | 5.3 Hit results (`5-3-1-greedy-selection`, `5-3-2-diverse-sampling`) *(empty)* |
| `  5-4-training-dynamics/` | 5.4 Analysis of training dynamics over rounds (`5-4-1-surrogate-model`, `5-4-2-s3gfn`) *(empty)* |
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
- `5-1-beta-calibration-k-ladder/` holds the three arm families cited in the
  `.tex` 5.1 TODO: `gp-arms/` (ExactGP / ELBO / PLL, with `K_selection.md`),
  `minimol-y/` and `minimol-pprop/`. The ladder PNGs those last two draw are
  committed under `4-2-mcdropout-minimol-ucb/6_1_y_scale_sixteen_arms/` and
  `9_2_pprop_what_K_costs/`.
