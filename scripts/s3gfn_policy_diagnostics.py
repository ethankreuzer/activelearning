"""How well does a saved S3-GFN policy match its target, and how noisy is its training signal?

    python scripts/s3gfn_policy_diagnostics.py <arm folder> [...]     # arms run with s3gfn_trace.py

For molecule x the target is log p(x) = log prior(x) + beta r(x) - log Z, so
d(x) = log p(x) - log prior(x) - beta r(x) should be the same number, -log Z, for every molecule.
Three sets: the arm's own pool, a random part of the prior sample, and its best 1% by score.

noise  standard deviation of d between two passes over the same molecule, with the policy in
       training mode (dropout on, random features redrawn) and in evaluation mode
slope  log p - log prior against beta r; 1 means the reward is fully expressed, 0 not at all
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from activelearning.sampler.s3gfn import losses, model as model_module

DEVICE = "cuda"
model = model_module.S3GFNModel.from_pretrained(
    "ibm-research/GP-MoLFormer-Uniq",
    tokenizer_name_or_path="ibm-research/MoLFormer-XL-both-10pct",
    trust_remote_code=True, device=DEVICE,
)
DOT = model.tokenizer.convert_tokens_to_ids(".")
_from_logits = losses.sequence_log_probabilities_from_logits


def use_block(blocked):
    """Score with or without the "." token, as the arm was trained."""
    def without_dot(shifted_logits, labels, pad_token_id):
        shifted_logits = shifted_logits.clone()
        shifted_logits[..., DOT] = torch.finfo(shifted_logits.dtype).min
        return _from_logits(shifted_logits, labels, pad_token_id)
    losses.sequence_log_probabilities_from_logits = without_dot if blocked else _from_logits


@torch.no_grad()
def log_p(score, smiles):
    out = []
    for i in range(0, len(smiles), 256):
        out.append(score(model.encode_smiles(list(smiles[i:i + 256]))).double().cpu().numpy())
    return np.concatenate(out)


prior_set = pd.read_csv(
    "outputs/ampc/k_ladder_minimol_det/prior/smart47/eval/gp_molformer_set.csv")
prior_set = prior_set.rename(columns={"SMILES": "x"})[["x", "score_pprop_mean_log"]]
rng = np.random.default_rng(0)
for arm in map(Path, sys.argv[1:]):
    params = json.loads((arm / "arm_params.json").read_text())
    beta, floor = params["beta"], params["log_score_floor"]
    use_block("nodot" in arm.name)
    model.policy.load_state_dict(torch.load(arm / "policy_final.pt", map_location=DEVICE))
    pool = pd.read_csv(arm / "artifacts/acquisition/general/round_0001/scored_samples.csv")
    sets = {
        "pool": pool.iloc[rng.choice(len(pool), 2048, replace=False)],
        "prior": prior_set.iloc[rng.choice(len(prior_set), 2048, replace=False)],
        "prior top 1%": prior_set.nlargest(838, "score_pprop_mean_log"),
    }
    print(f"\n{arm.name}  beta {beta}")
    for name, frame in sets.items():
        smiles = frame["x"].tolist()
        log_r = beta * np.maximum(frame["score_pprop_mean_log"].to_numpy(), floor)
        prior = log_p(model.prior_sequence_log_probabilities, smiles)
        model.policy.eval()
        a = log_p(model.policy_sequence_log_probabilities, smiles)
        b = log_p(model.policy_sequence_log_probabilities, smiles)
        model.policy.train()
        t = [log_p(model.policy_sequence_log_probabilities, smiles) for _ in range(4)]
        d = a - prior - log_r
        slope, _ = np.polyfit(log_r, a - prior, 1)
        noise = np.stack(t).std(axis=0, ddof=1)
        print(f"  {name:13s} d mean {d.mean():6.2f} sd {d.std():5.2f} | in training mode: "
              f"d mean {(t[0] - prior - log_r).mean():6.2f} sd {(t[0] - prior - log_r).std():5.2f} | "
              f"noise train {np.sqrt((noise ** 2).mean()):.2f} eval {np.std(a - b) / 2 ** .5:.4f} | "
              f"sd of beta r {log_r.std():.2f} | slope {slope:.2f}", flush=True)
