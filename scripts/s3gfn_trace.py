"""Run an S3-GFN arm while recording every string the policy generates, and its final weights.

Same command line as scripts/run_with_sigterm_flush.py. Extra files in run_writer.output_dir:

- ``trace_train.csv.gz``: step, finished, smiles, for every training generation, including the ones
  that never emit EOS and that the sampler drops before decoding.
- ``trace_generation.csv.gz``: the same for the first TRACE_GENERATIONS final generations.
- ``policy_final.pt``: the policy's state dict when the final generation starts.

Recording does not touch any random state, so training is the same as without it.

S3GFN_BLOCK_DOT=1 additionally removes the "." token: it is never sampled, and the policy and the
prior are both renormalized without it in the loss. No salt or counterion tail can then be written.

S3GFN_NO_DROPOUT=1 trains the policy in evaluation mode: no dropout, and fixed random features.
"""

import atexit
import gzip
import os
import sys
from pathlib import Path

import torch

from activelearning.sampler.s3gfn import losses, model as model_module, sampler as sampler_module

TRACE_GENERATIONS = 20_000
BLOCK_DOT = os.environ.get("S3GFN_BLOCK_DOT", "0") == "1"
OUT = Path(next(a.split("=", 1)[1] for a in sys.argv if a.startswith("run_writer.output_dir=")))

_state = {"phase": "train", "step": 0, "traced": 0, "dot": None}
_files = {}


def _write(phase, rows):
    if phase not in _files:
        OUT.mkdir(parents=True, exist_ok=True)
        _files[phase] = gzip.open(OUT / f"trace_{phase}.csv.gz", "wt")
        _files[phase].write("step,finished,smiles\n")
        atexit.register(_files[phase].close)
    _files[phase].writelines(f"{step},{int(done)},{text}\n" for step, done, text in rows)


def _dot_id(model):
    if _state["dot"] is None:
        _state["dot"] = model.tokenizer.convert_tokens_to_ids(".")
        assert model.tokenizer.convert_ids_to_tokens(_state["dot"]) == "."
    return _state["dot"]


_generate = model_module.S3GFNModel.generate


def generate(self, count, max_length, temperature=1.0, **kwargs):
    """The sampler's generate, recording the raw sequences before truncated ones are dropped."""
    if BLOCK_DOT:
        kwargs["suppress_tokens"] = [_dot_id(self)]
    raw = {}
    policy_generate = self.policy.generate

    def recording(*args, **kw):
        raw["ids"] = policy_generate(*args, **kw)
        return raw["ids"]

    self.policy.generate = recording
    try:
        result = _generate(self, count, max_length, temperature, **kwargs)
    finally:
        del self.policy.generate
    phase = _state["phase"]
    if phase == "train":
        _state["step"] += 1
    if phase == "train" or _state["traced"] < TRACE_GENERATIONS:
        _state["traced"] += count if phase == "generation" else 0
        finished = raw["ids"].eq(self.eos_token_id).any(dim=1).tolist()
        texts = self.tokenizer.batch_decode(raw["ids"], skip_special_tokens=True)
        _write(phase, [(_state["step"], d, t.replace(" ", "")) for d, t in zip(finished, texts)])
    return result


model_module.S3GFNModel.generate = torch.no_grad()(generate)

_final = sampler_module.S3GFNSampler._generate_final_candidates


def _generate_final_candidates(self, *, model, molecule_chem):
    torch.save({k: v.cpu() for k, v in model.policy.state_dict().items()}, OUT / "policy_final.pt")
    _state["phase"] = "generation"
    return _final(self, model=model, molecule_chem=molecule_chem)


sampler_module.S3GFNSampler._generate_final_candidates = _generate_final_candidates

if os.environ.get("S3GFN_NO_DROPOUT", "0") == "1":
    _new_round_model = sampler_module.S3GFNSampler._new_round_model

    def _without_dropout(self):
        model = _new_round_model(self)
        model.policy.eval()
        return model

    sampler_module.S3GFNSampler._new_round_model = _without_dropout

if BLOCK_DOT:
    _from_logits = losses.sequence_log_probabilities_from_logits
    DOT = None

    def _without_dot(shifted_logits, labels, pad_token_id):
        keep = torch.arange(shifted_logits.shape[-1], device=shifted_logits.device) != DOT
        low = torch.finfo(shifted_logits.dtype).min
        return _from_logits(torch.where(keep, shifted_logits, low), labels, pad_token_id)

    from transformers import AutoTokenizer

    _tokenizer = AutoTokenizer.from_pretrained(
        "ibm-research/MoLFormer-XL-both-10pct", trust_remote_code=True
    )
    DOT = _tokenizer.convert_tokens_to_ids(".")
    assert _tokenizer.convert_ids_to_tokens(DOT) == "."
    losses.sequence_log_probabilities_from_logits = _without_dot
    model_module.sequence_log_probabilities_from_logits = _without_dot

if __name__ == "__main__":
    from run_with_sigterm_flush import main

    print(f"tracing generations to {OUT}; '.' blocked: {BLOCK_DOT}", flush=True)
    main()
