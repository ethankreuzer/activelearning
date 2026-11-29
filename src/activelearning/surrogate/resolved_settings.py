"""What a built fixed-feature GP computes with, read from its objects.

The config names only what it lets a user set. The priors, the parameter bounds,
the starting values, the optimizer's stopping rules and GPyTorch's numerical
thresholds come from the libraries and from constants in the code. They are read
here from the model the run built, so the run record cannot drift from what ran.
Learned hyperparameters and data-fitted transforms change every round and are not
settings; the former are logged as round metrics.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import botorch.fit
import botorch.optim.fit
import gpytorch
import torch
from botorch.models.utils.assorted import gpt_posterior_settings
from botorch.models.utils.gpytorch_modules import MIN_INFERRED_NOISE_LEVEL

#: Longer tensors, such as ARD lengthscales, are summarized.
_MAX_LISTED_VALUES = 8
#: scipy's L-BFGS-B options whose defaults decide when a fit stops.
_LBFGSB_OPTIONS = (
    "maxcor",
    "ftol",
    "gtol",
    "eps",
    "maxfun",
    "maxiter",
    "maxls",
)
_NOISE_CONSTRAINT = "noise_covar.raw_noise_constraint"


def describe_fixed_feature_gp(surrogate: Any) -> dict[str, Any]:
    """Return the settings of a fitted fixed-feature GP.

    Parameters
    ----------
    surrogate : FixedFeatureGPSurrogate
        A surrogate whose model has been built.
    """
    model = surrogate.model
    mean_constant = getattr(model.mean_module, "raw_constant", None)
    return {
        "surrogate_class": _qualified_name(type(surrogate)),
        "model_class": _qualified_name(type(model)),
        "likelihood_class": _qualified_name(type(model.likelihood)),
        "marginal_log_likelihood_class": _qualified_name(type(surrogate.mll)),
        "mean": {
            "class": _qualified_name(type(model.mean_module)),
            "fixed": (
                None if mean_constant is None else not mean_constant.requires_grad
            ),
            "pinned_value_original_scale": surrogate._prior_mean,
        },
        "kernel": _kernel_record(model.covar_module),
        "priors": _prior_records(model),
        "constraints": _constraint_records(model, surrogate._noise_std_floor),
        "noise_std_floor_original_scale": surrogate._noise_std_floor,
        "initial_hyperparameters": surrogate._initial_hyperparameters,
        "input_transform": _transform_record(getattr(model, "input_transform", None)),
        "outcome_transform": _transform_record(
            getattr(model, "outcome_transform", None)
        ),
        "fit": _fit_record(surrogate),
        "numerics": _numerics_record(surrogate),
        "encoder": _encoder_record(surrogate._encoder),
    }


def _encoder_record(encoder: Any) -> dict[str, Any]:
    """Return the encoder's identity, or why it could not be read.

    Reading it hashes the checkpoint file; a failure there must not lose the
    rest of the surrogate's record.
    """
    try:
        return encoder.get_resolved_settings()
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
        return {
            "class": _qualified_name(type(encoder)),
            "error": f"{type(error).__name__}: {error}",
        }


def initial_hyperparameters(
    model: Any, *, mean_is_fixed: bool, noise_has_floor: bool
) -> dict[str, Any]:
    """Return the values a freshly built model starts its fit from.

    Values that depend on the training targets are left out: a pinned mean, in
    the targets' standardized units, and the noise under a floor given on the
    original scale.

    Parameters
    ----------
    model : gpytorch.models.ExactGP
        A model that has been built and not yet fitted.
    mean_is_fixed : bool
        Whether the constant mean is pinned.
    noise_has_floor : bool
        Whether a noise floor is set.
    """
    values: dict[str, Any] = {}
    for name, parameter in model.named_parameters():
        if mean_is_fixed and name.endswith("mean_module.raw_constant"):
            continue
        if noise_has_floor and name.endswith("noise_covar.raw_noise"):
            continue
        constraint = model.constraint_for_parameter_name(name)
        value = parameter.detach()
        if constraint is not None:
            value = constraint.transform(value)
        values[name.replace("raw_", "")] = _numbers(value)
    return values


def _qualified_name(item: Any) -> str:
    """Return a class's or function's module and name."""
    return f"{item.__module__}.{item.__qualname__}"


def _number(value: float) -> float | str:
    """Return a float, spelling out the non-finite ones JSON cannot hold."""
    return value if math.isfinite(value) else str(value)


def _numbers(value: Any) -> Any:
    """Return a tensor as a number, a short list, or a summary of a long one."""
    if not isinstance(value, torch.Tensor):
        return _number(value) if isinstance(value, float) else value
    flat = value.detach().reshape(-1).cpu().tolist()
    if len(flat) == 1:
        return _number(flat[0])
    if len(flat) <= _MAX_LISTED_VALUES:
        return [_number(item) for item in flat]
    return {
        "count": len(flat),
        "min": _number(min(flat)),
        "max": _number(max(flat)),
    }


def _kernel_record(kernel: Any) -> dict[str, Any]:
    """Return a kernel and the kernels it is composed of."""
    record: dict[str, Any] = {"class": type(kernel).__name__}
    for name in ("nu", "ard_num_dims"):
        value = getattr(kernel, name, None)
        if value is not None:
            record[name] = value
    active_dims = getattr(kernel, "active_dims", None)
    if active_dims is not None:
        record["active_dims"] = active_dims.tolist()
    base_kernel = getattr(kernel, "base_kernel", None)
    if base_kernel is not None:
        record["base_kernel"] = _kernel_record(base_kernel)
    children = getattr(kernel, "kernels", None)
    if children is not None:
        record["kernels"] = [_kernel_record(child) for child in children]
    return record


def _prior_records(model: Any) -> dict[str, Any]:
    """Return every prior in the model with its parameters."""
    records: dict[str, Any] = {}
    for name, _, prior, *_ in model.named_priors():
        records[name] = {"class": type(prior).__name__} | {
            key: _numbers(getattr(prior, key))
            for key in prior.arg_constraints
            if hasattr(prior, key)
        }
    return records


def _constraint_records(
    model: Any, noise_std_floor: float | None
) -> dict[str, Any]:
    """Return every parameter bound in the model."""
    records: dict[str, Any] = {}
    for name, constraint in model.named_constraints():
        transform = constraint._transform
        record: dict[str, Any] = {
            "class": type(constraint).__name__,
            # A function, or a module such as `Softplus(beta=1.0, ...)`.
            "transform": (
                None
                if transform is None
                else getattr(transform, "__name__", repr(transform))
            ),
        }
        if noise_std_floor is not None and name.endswith(_NOISE_CONSTRAINT):
            # In the targets' standardized units, so it moves with the data.
            record["lower_bound"] = (
                "max((noise_std_floor / outcome std)^2, "
                f"{MIN_INFERRED_NOISE_LEVEL})"
            )
        else:
            record["lower_bound"] = _numbers(constraint.lower_bound)
            record["upper_bound"] = _numbers(constraint.upper_bound)
            initial = constraint.initial_value
            if initial is not None:
                record["initial_value"] = _numbers(constraint.transform(initial))
        records[name] = record
    return records


def _transform_record(transform: Any) -> dict[str, Any] | None:
    """Return a transform's class and options, not what it learned from data."""
    if transform is None:
        return None
    record: dict[str, Any] = {"class": _qualified_name(type(transform))}
    for name in (
        "min_range",
        "_min_stdv",
        "learn_coefficients",
        "reverse",
        "transform_on_train",
        "transform_on_eval",
        "transform_on_fantasize",
    ):
        if hasattr(transform, name):
            record[name.lstrip("_")] = getattr(transform, name)
    return record


def _plain(value: Any) -> Any:
    """Return a fit argument in a form the run record can hold."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if callable(value) and hasattr(value, "__qualname__"):
        return _qualified_name(value)
    return repr(value)


def _fit_record(surrogate: Any) -> dict[str, Any]:
    """Return how the marginal likelihood is optimized, defaults included."""
    fit_kwargs = surrogate.fit_kwargs
    custom = surrogate.custom_fit_function
    record: dict[str, Any] = {
        "optimize_hyperparameters": surrogate.optimize_hyperparameters,
        "function": (
            _qualified_name(botorch.fit.fit_gpytorch_mll)
            if custom is None
            else _plain(custom)
        ),
        "fit_kwargs": _plain(fit_kwargs),
    }
    if custom is not None:
        return record

    # The rest are the defaults `fit_gpytorch_mll` passes down for an exact GP,
    # overridden by anything in `fit_kwargs`.
    attempts = inspect.signature(botorch.fit._fit_fallback).parameters
    for name in ("max_attempts", "pick_best_of_all_attempts"):
        record[name] = fit_kwargs.get(name, attempts[name].default)
    record["warning_handler"] = _plain(
        fit_kwargs.get("warning_handler", attempts["warning_handler"].default)
    )
    optimizer_kwargs = fit_kwargs.get("optimizer_kwargs") or {}
    scipy_fit = inspect.signature(botorch.optim.fit.fit_gpytorch_mll_scipy)
    method = optimizer_kwargs.get("method", scipy_fit.parameters["method"].default)
    record["method"] = method
    options = dict(optimizer_kwargs.get("options") or {})
    if method == "L-BFGS-B":
        from scipy.optimize import _lbfgsb_py

        defaults = inspect.signature(_lbfgsb_py._minimize_lbfgsb).parameters
        options = {
            name: defaults[name].default
            for name in _LBFGSB_OPTIONS
            if name in defaults
        } | options
    record["optimizer_options"] = _plain(options)
    return record


def _numerics_record(surrogate: Any) -> dict[str, Any]:
    """Return how linear systems are solved while fitting and when predicting.

    The surrogate's ``max_cholesky_size`` applies only inside its fit context.
    Predictions run outside it, under GPyTorch's thresholds and the settings
    BoTorch's ``posterior`` turns on, so the two are recorded separately, each
    with the method those thresholds select for this training set.
    """
    train_size = int(surrogate._train_X.shape[0])
    dtype = surrogate._train_X.dtype
    settings = gpytorch.settings

    with surrogate._fit_context():
        threshold = settings.max_cholesky_size.value()
        fit = {
            "max_cholesky_size": threshold,
            "solves": (
                "cholesky"
                if train_size <= threshold
                else "iterative (conjugate gradients and Lanczos)"
            ),
            "cholesky_jitter": settings.cholesky_jitter.value(dtype),
            "cholesky_max_tries": settings.cholesky_max_tries.value(),
        }

    with gpt_posterior_settings():
        threshold = settings.max_cholesky_size.value()
        fast_pred_var = settings.fast_pred_var.on()
        rank = settings.max_root_decomposition_size.value()
        exact = train_size <= threshold
        mean_solve = "cholesky" if exact else "preconditioned conjugate gradients"
        if not fast_pred_var:
            variance = mean_solve
        else:
            variance = "cholesky" if exact else f"Lanczos (LOVE) of rank {rank}"
        prediction = {
            "max_cholesky_size": threshold,
            "fast_pred_var": fast_pred_var,
            "mean_solve": mean_solve,
            "variance_method": variance,
            "max_root_decomposition_size": rank,
            "eval_cg_tolerance": settings.eval_cg_tolerance.value(),
            "max_cg_iterations": settings.max_cg_iterations.value(),
            "max_preconditioner_size": settings.max_preconditioner_size.value(),
            "min_preconditioning_size": settings.min_preconditioning_size.value(),
        }

    return {"dtype": str(dtype), "fit": fit, "prediction": prediction}
