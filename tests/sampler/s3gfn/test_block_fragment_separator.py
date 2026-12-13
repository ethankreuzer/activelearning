"""Blocking the fragment separator: the policy can write no salt or counter-ion tail."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from activelearning.sampler.config import S3GFNSamplerConfig
from activelearning.sampler.s3gfn.losses import (
    block_tokens,
    sequence_log_probabilities,
)
from activelearning.sampler.s3gfn.model import S3GFNModel, _PriorSequenceScorer
from tests.sampler.s3gfn.conftest import FakeTokenizer

DOT = 4


class _Tokenizer(FakeTokenizer):
    @staticmethod
    def get_vocab():
        return {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, ".": DOT, "O": 5}


class _NoDotTokenizer(FakeTokenizer):
    @staticmethod
    def get_vocab():
        return {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3}


class _LanguageModel(nn.Module):
    """The same next-token distribution at every position."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([0.0, 0.1, 0.5, 1.0, 3.0, 0.7]))

    def forward(self, input_ids, attention_mask=None):
        del attention_mask
        logits = self.bias.expand(input_ids.shape[0], input_ids.shape[1], -1)
        return type("Output", (), {"logits": logits})()


def _model(block: bool) -> S3GFNModel:
    return S3GFNModel(
        policy=_LanguageModel(),
        prior=_LanguageModel(),
        tokenizer=_Tokenizer(),
        block_fragment_separator=block,
    )


def test_blocked_tokens_get_no_probability_and_the_rest_renormalize() -> None:
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

    probabilities = torch.softmax(block_tokens(logits, [3]), dim=-1)

    assert probabilities[0, 3] == 0.0
    assert torch.allclose(probabilities[0, :3], torch.softmax(logits[0, :3], dim=-1))
    assert block_tokens(logits, ()) is logits


def test_the_policy_and_both_prior_scorers_leave_the_separator_out() -> None:
    model = _model(block=True)
    input_ids = torch.tensor([[1, 3, 5, 2]])
    kept = torch.tensor([0, 1, 2, 3, 5])
    log_p = torch.log_softmax(model.policy.bias[kept], dim=-1)
    expected = log_p[3] + log_p[4] + log_p[2]

    scorer = _PriorSequenceScorer(
        model.prior, model.pad_token_id, model.blocked_token_ids
    )
    for scored in (
        model.policy_sequence_log_probabilities(input_ids),
        model.prior_sequence_log_probabilities(input_ids),
        scorer(input_ids),
    ):
        assert scored.item() == pytest.approx(expected.item())


def test_the_blocked_token_gets_no_gradient() -> None:
    model = _model(block=True)
    model.policy_sequence_log_probabilities(torch.tensor([[1, 3, 2]])).sum().backward()
    assert model.policy.bias.grad[DOT] == 0.0
    assert torch.isfinite(model.policy.bias.grad).all()


def test_generation_is_told_to_suppress_the_separator_only_when_blocked() -> None:
    arguments = {"count": 2, "max_length": 8, "temperature": 1.0}
    assert _model(True).sampling_arguments(**arguments)["suppress_tokens"] == [DOT]
    assert "suppress_tokens" not in _model(False).sampling_arguments(**arguments)


def test_scoring_is_unchanged_when_nothing_is_blocked() -> None:
    model = _model(block=False)
    input_ids = torch.tensor([[1, 3, 2]])
    expected = sequence_log_probabilities(model.policy, input_ids, pad_token_id=0)
    assert torch.equal(model.policy_sequence_log_probabilities(input_ids), expected)


def test_a_vocabulary_without_a_separator_is_refused() -> None:
    with pytest.raises(ValueError, match="no '.' token"):
        S3GFNModel(
            policy=_LanguageModel(),
            prior=_LanguageModel(),
            tokenizer=_NoDotTokenizer(),
            block_fragment_separator=True,
        )


def test_the_setting_is_off_by_default_and_read_from_the_config() -> None:
    base = {"n_samples": 1, "fidelities": [1]}
    assert S3GFNSamplerConfig(**base).block_fragment_separator is False
    enabled = S3GFNSamplerConfig(**base, block_fragment_separator=True)
    assert enabled.block_fragment_separator is True
    assert enabled.build().block_fragment_separator is True
