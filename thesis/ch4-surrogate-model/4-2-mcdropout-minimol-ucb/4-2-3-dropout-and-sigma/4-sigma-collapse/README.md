# 4.2.3.1 — does the MC spread respond to new labels, and where?

## The live design: the dose ladder

`plot_dose_ladder.py` draws the figure, from `finetune_minimol/outputs/label_dose/`
(`src/label_dose_ladder.py`, `scripts/label_dose_ladder.sbatch`):

```bash
/home/mila/k/kreuzere/activelearning/.venv/bin/python plot_dose_ladder.py
```

24 refits = **4 doses** (500 / 1,500 / 5,000 / 15,000) x **2 placements** x **3 surrogate seeds**.

Both placements label a fixed 30,000-molecule pool, so the dose varies the amount of label while
the labelled region is held constant, and the doses are nested (raising the dose adds labels to
the smaller dose's set rather than redrawing):

* `tail` — the 30,000 highest predicted means, mean predicted pProp **4.29**
* `uniform` — 30,000 drawn at random from the screen, mean predicted pProp **2.08**, the
  screen's own mean

**The two placements are the point.** If sigma is model uncertainty it should fall around
whichever pool was labelled, so the two arms should fall in different *places*. If both fall in
the same place, sigma is tracking the prediction rather than where the data arrived.

Each run also withholds a matched set the same size as its labelled set, drawn from the same
pool by the same coin, so the labelled-minus-withheld contrast is available at every dose as a
memorisation check at no extra cost. The no-new-labels control is the other seeds' base models:
the same data and recipe under a different training seed.

## Superseded

### `label_sanity_check.py` — one dose, one region

5,000 labels from the top-10k acquisition region, one refit, two seeds. It established that the
fall is real (19.4% and 26.9% against -1.4% and 1.3% for a differently-seeded refit on the same
data), and that the labelled and withheld halves fall identically, so the surrogate is not
merely memorising the rows it trained on (`holdout_refit.py`'s randomised contrast: +0.31% and
-0.22%, both intervals covering zero).

What it could not do is separate **"labels arrived nearby"** from **"this is the top of the
predicted range"**, because every pick came from that top. Sigma tracks the predicted mean at
rho ~ 0.80, so that confound is not a technicality. The dose ladder adds the uniform arm to
break it, and the ladder to turn one point into a response curve.

### `sigma_collapse.py` — the matched-control analysis

Its control is not identified at low kappa: a pick is a deterministic function of
`mean + kappa*sigma`, so no control group shares the picks' (mean, sigma) while differing in
whether its labels arrived. `cross_arm_did.py` is the difference-in-differences variant, and
parallel trends fails there. Both are kept as the record of why randomisation was needed.
