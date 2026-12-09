# 9.3 — sanity check: does the MC spread fall when labels arrive?

Table 9.3 of `activelearning/THESIS_MINIMOL_UCB_OUTLINE.md` comes from `label_sanity_check.py`,
which writes `label_sanity_check.csv`:

```bash
/home/mila/k/kreuzere/finetune_minimol/.venv/bin/python label_sanity_check.py
```

## Superseded: the matched-control analysis

The notes below describe `sigma_collapse.py`, which no longer supplies a table in the outline: its
control is not identified at low κ.

```bash
/home/mila/k/kreuzere/finetune_minimol/.venv/bin/python sigma_collapse.py
```

Reads the 2026-12-01 three-round κ replay
(`finetune_minimol/outputs/kappa_replay/kappa{0,5,10,20,50}/seed{0,1}/round{1,2,3}/`), which
refit the surrogate from scratch each round and saved all T = 100 screen passes, so
`round r picks → refit → round r+1 passes` is on disk. Writes `sigma_collapse.csv`.

**The matched control is load-bearing.** σ rises with the predicted mean and the picks are the
high-mean tail, so comparing their before/after ratio against *all* unpicked molecules mixes
"labels arrived" with "high prediction". `ratio_rest` is that naive control and it inverts the
r2 → r3 conclusion: it reads 0.95–0.99 against a picked ratio of 0.94–1.02, i.e. no effect,
while matching on the round-r mean in 50 quantile bins shows the control *rising* to 1.07–1.29
and so an excess collapse of 0.78–0.90. Read `excess_matched`, not `excess`.

Columns: `ratio_picked` = σ after / σ before on this round's picks; `ratio_rest` = the same on
never-picked rows (naive, kept only to show why it misleads); `ratio_rest_matched` = the same on
never-picked rows matched to the picks on the round-r predicted mean; `excess*` = picked ratio
over control ratio, so below 1 means σ fell further where labels arrived.

Every row in the refit's training set is excluded from the control, while only the current
round's picks set the matching weights — those are different sets from round 2 onward.
