"""Loss functions for sequence-based S3-GFN training."""

from __future__ import annotations

# Adapted from hyeonahkimm/s3gfn; see THIRD_PARTY_NOTICES.md.

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as functional
from torch import Tensor


def block_tokens(logits: Tensor, token_ids: Sequence[int]) -> Tensor:
    """Give some tokens zero probability, so a softmax renormalizes over the others.

    Parameters
    ----------
    logits : Tensor
        Logits whose last dimension is the vocabulary.
    token_ids : Sequence[int]
        Vocabulary ids to block. Empty returns ``logits`` unchanged.

    Returns
    -------
    Tensor
        Logits with the blocked entries at the dtype's lowest finite value, which
        keeps a sequence that contains a blocked token finite.
    """
    if not token_ids:
        return logits
    blocked = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    blocked[list(token_ids)] = True
    return logits.masked_fill(blocked, torch.finfo(logits.dtype).min)


def sequence_log_probabilities_from_logits(
    shifted_logits: Tensor,
    labels: Tensor,
    pad_token_id: int,
) -> Tensor:
    """Sum next-token log probabilities over non-padding labels.

    This is the shared scoring core: ``shifted_logits[:, i]`` must be the
    distribution predicting ``labels[:, i]``. Padding labels contribute zero,
    while EOS is included because it is a regular non-padding label.

    Parameters
    ----------
    shifted_logits : Tensor
        Logits aligned to ``labels`` with shape
        ``(batch, sequence_length - 1, vocabulary_size)``.
    labels : Tensor
        Next-token targets with shape ``(batch, sequence_length - 1)``.
    pad_token_id : int
        Token id excluded from the sequence sum.

    Returns
    -------
    Tensor
        Sequence log probabilities with shape ``(batch,)``.

    Raises
    ------
    ValueError
        If the logits do not align with the shifted labels.
    """
    if shifted_logits.shape[:2] != labels.shape:
        raise ValueError(
            "The causal LM logits must align with the shifted sequence labels."
        )

    token_log_probabilities = functional.log_softmax(shifted_logits, dim=-1).gather(
        dim=-1,
        index=labels.unsqueeze(-1),
    )
    token_log_probabilities = token_log_probabilities.squeeze(-1)
    return token_log_probabilities.masked_fill(
        labels.eq(pad_token_id),
        0.0,
    ).sum(dim=-1)


def sequence_log_probabilities(
    causal_lm: Any,
    input_ids: Tensor,
    pad_token_id: int,
    blocked_token_ids: Sequence[int] = (),
) -> Tensor:
    """Compute one autoregressive log probability per padded sequence.

    The model receives all tokens except the last and each position is scored
    against the next token. Padding labels are masked, while EOS is included
    because it is a regular non-padding label.

    Parameters
    ----------
    causal_lm : Any
        Hugging Face compatible causal language model.
    input_ids : Tensor
        Integer tensor with shape ``(batch, sequence_length)``.
    pad_token_id : int
        Token id excluded from the sequence sum.
    blocked_token_ids : Sequence[int], optional
        Token ids given zero probability; the others are renormalized.

    Returns
    -------
    Tensor
        Sequence log probabilities with shape ``(batch,)``.

    Raises
    ------
    ValueError
        If ``input_ids`` is not a matrix, ``pad_token_id`` is negative, or
        the causal-model logits do not align with the shifted labels.
    TypeError
        If ``input_ids`` does not contain integer token ids.
    """
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, sequence_length).")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("input_ids must contain integer token ids.")
    if pad_token_id < 0:
        raise ValueError("pad_token_id must be nonnegative.")

    batch_size, sequence_length = input_ids.shape
    if batch_size == 0 or sequence_length < 2:
        return torch.zeros(batch_size, device=input_ids.device)

    model_input_ids = input_ids[:, :-1]
    labels = input_ids[:, 1:]
    attention_mask = model_input_ids.ne(pad_token_id).long()
    outputs = causal_lm(
        input_ids=model_input_ids,
        attention_mask=attention_mask,
    )
    return sequence_log_probabilities_from_logits(
        block_tokens(outputs.logits, blocked_token_ids),
        labels=labels,
        pad_token_id=pad_token_id,
    )


def relative_trajectory_balance_loss(
    policy_log_probabilities: Tensor,
    prior_log_probabilities: Tensor,
    reward_scores: Tensor,
    log_z: Tensor,
    beta: float = 1.0,
) -> Tensor:
    """Compute the mean squared relative trajectory-balance residual.

    For a trajectory ``tau`` ending at molecule ``x``, relative TB matches
    the log ratio ``log((Z * P_policy(tau)) / (R(x) * P_prior(tau)))``.

    This function represents the positive reward as ``R(x) = exp(beta * r(x))``
    and receives ``r(x)`` through the ``reward_scores`` argument.  Consequently,
    ``beta * reward_scores`` is ``log R(x)``. The argument is therefore an
    acquisition score, not ``R(x)`` itself, and must not be passed through
    ``log`` again. This convention also allows reward scores to be negative.

    Parameters
    ----------
    policy_log_probabilities : Tensor
        Trainable policy sequence log probabilities.
    prior_log_probabilities : Tensor
        Frozen prior sequence log probabilities.
    reward_scores : Tensor
        Finite acquisition reward scores ``r(x)`` aligned with the trajectories.
        They define the positive reward through ``R(x) = exp(beta * r(x))``.
    log_z : Tensor
        Trainable scalar log normalizer.
    beta : float
        Reward inverse-temperature coefficient.

    Returns
    -------
    Tensor
        Scalar mean squared RTB residual.

    Raises
    ------
    ValueError
        If tensor shapes do not align, ``log_z`` is not scalar, ``beta`` is
        not finite, or a reward score is non-finite.
    """
    if policy_log_probabilities.ndim != 1:
        raise ValueError("policy_log_probabilities must be one-dimensional.")
    if prior_log_probabilities.shape != policy_log_probabilities.shape:
        raise ValueError("prior and policy log probabilities must have equal shape.")
    if reward_scores.shape != policy_log_probabilities.shape:
        raise ValueError("Reward scores must align with policy log probabilities.")
    if log_z.numel() != 1:
        raise ValueError("log_z must be scalar.")
    if not math.isfinite(beta):
        raise ValueError("beta must be finite.")
    if not torch.isfinite(reward_scores).all():
        raise ValueError("Reward scores must be finite.")
    if policy_log_probabilities.numel() == 0:
        return log_z.sum() * 0.0

    target = prior_log_probabilities.detach() + beta * reward_scores
    residual = log_z.reshape(()) + policy_log_probabilities - target
    return residual.square().mean()


def vargrad_loss(
    policy_log_probabilities: Tensor,
    prior_log_probabilities: Tensor,
    reward_scores: Tensor,
    beta: float = 1.0,
) -> Tensor:
    """Compute the VarGrad objective: RTB with ``log_z`` solved for per batch.

    The RTB residual is ``log_z + log p_policy - log p_prior - beta * r``. The
    ``log_z`` minimising its mean square is just the negative batch mean of the
    rest, so substituting it back leaves the *variance* of

    ``d = log p_policy - log p_prior - beta * r``.

    This is the same objective with the normalizer eliminated rather than
    learned. Two consequences matter here. An offset shared by the whole batch
    contributes no gradient, so there is no ``initial_log_z`` to place wrongly
    and no feedback loop in which a badly placed one suppresses the very
    molecules whose gradients would correct it. In exchange the signal is
    purely *within* batch: a single trajectory has zero variance and therefore
    no gradient, and a near-constant reward leaves little to learn from.

    The population variance is used, matching
    :func:`relative_trajectory_balance_loss`, which also averages rather than
    applying Bessel's correction.

    Parameters
    ----------
    policy_log_probabilities : Tensor
        Policy sequence log probabilities, one per trajectory.
    prior_log_probabilities : Tensor
        Frozen prior sequence log probabilities, aligned with the policy's.
    reward_scores : Tensor
        Acquisition reward scores ``r(x)``, with ``log R(x) = beta * r(x)``.
    beta : float, optional
        Reward inverse-temperature coefficient.

    Returns
    -------
    Tensor
        Scalar variance of the residual, zero for an empty or single-trajectory
        batch.

    Raises
    ------
    ValueError
        If tensor shapes do not align, ``beta`` is not finite, or a reward
        score is non-finite.
    """
    if policy_log_probabilities.ndim != 1:
        raise ValueError("policy_log_probabilities must be one-dimensional.")
    if prior_log_probabilities.shape != policy_log_probabilities.shape:
        raise ValueError("prior and policy log probabilities must have equal shape.")
    if reward_scores.shape != policy_log_probabilities.shape:
        raise ValueError("Reward scores must align with policy log probabilities.")
    if not math.isfinite(beta):
        raise ValueError("beta must be finite.")
    if not torch.isfinite(reward_scores).all():
        raise ValueError("Reward scores must be finite.")
    if policy_log_probabilities.numel() == 0:
        return policy_log_probabilities.sum() * 0.0

    residual = (
        policy_log_probabilities
        - prior_log_probabilities.detach()
        - beta * reward_scores
    )
    # Gradients flow through the mean as well; that is what makes the shared
    # offset cancel instead of being pushed on.
    return (residual - residual.mean()).square().mean()


def implied_log_z(
    policy_log_probabilities: Tensor,
    prior_log_probabilities: Tensor,
    reward_scores: Tensor,
    beta: float = 1.0,
) -> Tensor:
    """Return the ``log_z`` this batch implies, as VarGrad effectively uses.

    Under VarGrad the normalizer is never a parameter, but the value it would
    have taken is still the most useful single number about the batch: it is
    what ``initial_log_z`` should be set to if the run is switched back to RTB.

    Parameters
    ----------
    policy_log_probabilities : Tensor
        Policy sequence log probabilities, one per trajectory.
    prior_log_probabilities : Tensor
        Frozen prior sequence log probabilities, aligned with the policy's.
    reward_scores : Tensor
        Acquisition reward scores ``r(x)``.
    beta : float, optional
        Reward inverse-temperature coefficient.

    Returns
    -------
    Tensor
        Detached scalar, or a zero scalar for an empty batch.
    """
    if policy_log_probabilities.numel() == 0:
        return torch.zeros((), dtype=torch.float64)
    with torch.no_grad():
        residual = (
            policy_log_probabilities.detach().double()
            - prior_log_probabilities.detach().double()
            - beta * reward_scores.detach().double()
        )
        return -residual.mean()


def relative_trajectory_balance_diagnostics(
    policy_log_probabilities: Tensor,
    prior_log_probabilities: Tensor,
    reward_scores: Tensor,
    log_z: Tensor,
    beta: float = 1.0,
) -> Tensor:
    """Summarise one batch's RTB residual without building a graph.

    The loss is the mean *squared* residual, which cannot tell a ``log_z`` that
    sits at the wrong level from a policy that has not matched the reward's
    shape. The signed mean isolates the first and the standard deviation the
    second. The mean log ratio ``log p_policy - log p_prior`` is, on molecules
    the policy itself sampled, a one-batch estimate of ``KL(policy || prior)``:
    how far fine-tuning has moved the policy.

    Parameters
    ----------
    policy_log_probabilities : Tensor
        Policy sequence log probabilities, one per trajectory.
    prior_log_probabilities : Tensor
        Frozen prior sequence log probabilities, aligned with the policy's.
    reward_scores : Tensor
        Acquisition reward scores ``r(x)``, with ``log R(x) = beta * r(x)``.
    log_z : Tensor
        Scalar log normalizer.
    beta : float
        Reward inverse-temperature coefficient.

    Returns
    -------
    Tensor
        A detached float64 tensor ``[residual mean, residual standard deviation,
        mean log ratio]``, in nats. The standard deviation is the population one,
        so a single trajectory gives zero rather than NaN.

    Raises
    ------
    ValueError
        If the batch is empty.
    """
    if policy_log_probabilities.numel() == 0:
        raise ValueError("RTB diagnostics need at least one trajectory.")
    with torch.no_grad():
        log_ratio = (
            policy_log_probabilities.detach().double()
            - prior_log_probabilities.detach().double()
        )
        residual = (
            log_z.detach().double().reshape(())
            + log_ratio
            - beta * reward_scores.detach().double()
        )
        return torch.stack(
            [
                residual.mean(),
                (residual - residual.mean()).square().mean().sqrt(),
                log_ratio.mean(),
            ]
        )


def negative_replay_contrastive_loss(
    positive_log_probabilities: Tensor,
    negative_log_probabilities: Tensor,
) -> Tensor:
    """Compute the S3-GFN contrastive auxiliary loss.

    Each positive is contrasted against the mean negative trajectory
    probability:

    ``-log(exp(pos) / (exp(pos) + mean_j exp(neg_j)))``.

    This is the normalized replay objective used by the upstream S3-GFN
    implementation. Averaging the negative probability mass keeps the
    auxiliary-loss scale independent of the number of sampled negatives, and
    averaging the positive terms keeps it independent of the positive batch
    size.

    Parameters
    ----------
    positive_log_probabilities : Tensor
        Sequence log probabilities for positive replay trajectories.
    negative_log_probabilities : Tensor
        Sequence log probabilities for negative replay trajectories.

    Raises
    ------
    ValueError
        If either input is not one-dimensional.

    Returns
    -------
    Tensor
        Scalar contrastive loss.
    """
    if positive_log_probabilities.ndim != 1:
        raise ValueError("positive_log_probabilities must be one-dimensional.")
    if negative_log_probabilities.ndim != 1:
        raise ValueError("negative_log_probabilities must be one-dimensional.")
    if (
        positive_log_probabilities.numel() == 0
        or negative_log_probabilities.numel() == 0
    ):
        return positive_log_probabilities.sum() * 0.0

    negative_log_mass = torch.logsumexp(
        negative_log_probabilities,
        dim=0,
    ) - math.log(float(negative_log_probabilities.numel()))
    per_positive_loss = (
        torch.logaddexp(positive_log_probabilities, negative_log_mass)
        - positive_log_probabilities
    )
    return per_positive_loss.mean()
