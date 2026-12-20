"""Shared loader for the docked K probe (jobs/submit_k_probe_nibi.sh): smart47, deterministic
PPropMean arm, one round, 5,000 docks, K in {300, 1000}, seeds 42-44, copied from Nibi into
outputs/ampc/refit_minimol_al/kprobe-smart47-K<K>-s<seed>/.

Only the diverse part of the dock set (3,500 of 5,000: predicted-pProp ranking with a Tanimoto
0.7 skip) is used. The stratified part (1,500, drawn from bands below it) hits under 1% at both K.
Failed docks (about 2-3% per arm, mostly dock64_no_pose_or_score) are dropped from the denominators.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common import BLUE, GREY, INK, ORANGE, STYLE, plt, save  # noqa: E402,F401

REPO = Path(__file__).resolve().parents[5]
RUNS = REPO / "outputs/ampc/refit_minimol_al"
KS, SEEDS, CUT = (300, 1000), (42, 43, 44), 3.5
COLOUR = {300: BLUE, 1000: ORANGE}


def docked(k, seed, part="diverse"):
    d = RUNS / f"kprobe-smart47-K{k}-s{seed}/artifacts/acquisition/general/round_0001/selected_samples.csv"
    df = pd.read_csv(d, usecols=["selection_part", "dock3_pprop"])
    df = df[df["selection_part"] == part].dropna(subset=["dock3_pprop"])
    return df["dock3_pprop"].to_numpy()
