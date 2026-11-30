"""What a built fixed-feature or variational GP computes with.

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
from torch.optim import Adam

from activelearning.surrogate.objectives import resolve_variational_objective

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


def describe_variational_gp(
    surrogate: Any,
    *,
    training_cholesky_jitter: float,
    gradient_clip_norm: float,
    min_input_range: float,
) -> dict[str, Any]:
    """Return the settings of a built variational GP.

    The entries shared with :func:`describe_fixed_feature_gp` have the same
    names, so a switch between the two models records what changed. Nothing here
    depends on the training rows, so refits record nothing new.

    Parameters
    ----------
    surrogate : VariationalGPSurrogate
        A surrogate whose model has been built.
    training_cholesky_jitter : float
        Cholesky jitter in force during the training steps.
    gradient_clip_norm : float
        Largest gradient norm of a training step.
    min_input_range : float
        Feature range below which input scaling leaves a feature unscaled.
    """
    gp = surrogate._gp_model
    likelihood = surrogate._likelihood
    training = surrogate._training
    strategy = gp.variational_strategy
    mean_constant = getattr(gp.mean_module, "raw_constant", None)
    dtype = surrogate.dtype

    likelihood_constraints = _constraint_records(likelihood, None)
    noise_floor = surrogate._noise_floor
    if noise_floor is not None:
        # In the targets' standardized units, so it moves with the data.
        for name, record in likelihood_constraints.items():
            if name.endswith(_NOISE_CONSTRAINT):
                record.pop("initial_value", None)
                record["lower_bound"] = "noise_floor / (outcome std)^2" + (
                    f", at least {MIN_INFERRED_NOISE_LEVEL}"
                    if surrogate._noise_prior
                    else ""
                )

    inducing: dict[str, Any] = {
        "count": surrogate._num_inducing,
        "initialization": surrogate._inducing_init,
        "learned_locations": strategy.inducing_points.requires_grad,
    }
    if surrogate._inducing_init != "random":
        inducing |= {
            "strata_quantiles": list(surrogate._inducing_strata_quantiles),
            "strata_fractions": list(surrogate._inducing_strata_fractions),
            "seed": surrogate._inducing_init_seed,
        }
    if surrogate._inducing_init == "kmeans":
        inducing["kmeans_max_rows"] = surrogate._inducing_kmeans_max_rows

    adam = inspect.signature(Adam).parameters
    return {
        "surrogate_class": _qualified_name(type(surrogate)),
        "model_class": _qualified_name(type(gp)),
        "likelihood_class": _qualified_name(type(likelihood)),
        "marginal_log_likelihood_class": resolve_variational_objective(training),
        "variational": {
            "strategy_class": _qualified_name(type(strategy)),
            "distribution_class": _qualified_name(
                type(strategy._variational_distribution)
            ),
            "inducing_points": inducing,
        },
        "mean": {
            "class": _qualified_name(type(gp.mean_module)),
            "fixed": (
                None if mean_constant is None else not mean_constant.requires_grad
            ),
            "pinned_value_original_scale": surrogate._prior_mean,
        },
        "kernel": _kernel_record(gp.covar_module),
        "priors": _prior_records(gp)
        | {
            f"likelihood.{name}": record
            for name, record in _prior_records(likelihood).items()
        },
        "constraints": _constraint_records(gp, None)
        | {
            f"likelihood.{name}": record
            for name, record in likelihood_constraints.items()
        },
        "noise_floor_variance_original_scale": noise_floor,
        "initial_hyperparameters": surrogate._initial_hyperparameters,
        "input_transform": (
            {
                "class": "per-feature min-max to [0, 1] over the training rows",
                "min_range": min_input_range,
            }
            if surrogate._scale_inputs
            else None
        ),
        "outcome_transform": (
            {"class": "standardize to the training targets' mean and std"}
            if surrogate._standardize_outputs
            else None
        ),
        "fit": {
            "optimizer": _qualified_name(Adam),
            "optimizer_options": {
                name: _plain(adam[name].default)
                for name in ("betas", "eps", "weight_decay", "amsgrad")
            },
            "epochs": training.epochs,
            "lr": training.lr,
            "lr_schedule": getattr(training, "lr_schedule", "constant"),
            "lr_min": getattr(training, "lr_min", 0.0),
            "batch_size": getattr(training, "batch_size", None),
            "gradient_clip_norm": gradient_clip_norm,
            "shuffle_seed": surrogate.runtime_context.seed,
            "state_path": _plain(
                None
                if surrogate._state_path is None
                else str(surrogate._state_path)
            ),
        },
        "numerics": {
            "dtype": str(dtype),
            "fit": _solver_switches()
            | {
                "cholesky_jitter": training_cholesky_jitter,
                "cholesky_max_tries": gpytorch.settings.cholesky_max_tries.value(),
                "variational_cholesky_jitter": (
                    gpytorch.settings.variational_cholesky_jitter.value(dtype)
                ),
            },
            "prediction": _solver_switches()
            | {
                "cholesky_jitter": gpytorch.settings.cholesky_jitter.value(dtype),
                "cholesky_max_tries": gpytorch.settings.cholesky_max_tries.value(),
                "variational_cholesky_jitter": (
                    gpytorch.settings.variational_cholesky_jitter.value(dtype)
                ),
            },
        },
        "encoder": _encoder_record(surrogate._encoder),
    }


def initial_variational_hyperparameters(surrogate: Any) -> dict[str, Any]:
    """Return the values a freshly built variational GP starts its fit from.

    The variational parameters and inducing locations are drawn from the data, so
    they are left out, as are a pinned mean and the noise under a floor, which
    are in the targets' standardized units.

    Parameters
    ----------
    surrogate : VariationalGPSurrogate
        A surrogate whose model has been built and not yet fitted.
    """
    gp = surrogate._gp_model
    kernel = gp.covar_module
    values = {
        "covar_module.outputscale": _numbers(kernel.outputscale),
        "covar_module.base_kernel.lengthscale": _numbers(
            kernel.base_kernel.lengthscale
        ),
    }
    if surrogate._prior_mean is None:
        values["mean_module.constant"] = _numbers(gp.mean_module.constant)
    if surrogate._noise_floor is None:
        values["likelihood.noise_covar.noise"] = _numbers(surrogate._likelihood.noise)
    return values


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


def _solver_switches() -> dict[str, Any]:
    """Return the settings in force that choose between Cholesky and iteration.

    An iterative method runs only if its ``fast_computations`` switch is on
    *and* the matrix is larger than ``max_cholesky_size``. Importing BoTorch
    turns all three switches off, so the size limit alone does not say what ran.
    """
    fast = gpytorch.settings.fast_computations
    return {
        "max_cholesky_size": gpytorch.settings.max_cholesky_size.value(),
        "fast_computations": {
            "solves": fast.solves.on(),
            "covar_root_decomposition": fast.covar_root_decomposition.on(),
            "log_prob": fast.log_prob.on(),
        },
    }


def _numerics_record(surrogate: Any) -> dict[str, Any]:
    """Return how linear systems are solved while fitting and when predicting.

    The two are read separately, each under its own settings: the surrogate's
    fit context, and the settings BoTorch's ``posterior`` adds. Each names the
    method those settings select for this training set, and the options of an
    iterative method appear only when one is selected.
    """
    train_size = int(surrogate._train_X.shape[0])
    dtype = surrogate._train_X.dtype
    settings = gpytorch.settings

    def cholesky_options() -> dict[str, Any]:
        return {
            "cholesky_jitter": settings.cholesky_jitter.value(dtype),
            "cholesky_max_tries": settings.cholesky_max_tries.value(),
        }

    with surrogate._fit_context():
        fit = _solver_switches() | cholesky_options()
        iterative = (
            fit["fast_computations"]["log_prob"]
            and train_size > fit["max_cholesky_size"]
        )
        fit["log_likelihood_method"] = (
            "iterative (conjugate gradients and Lanczos)" if iterative else "cholesky"
        )

    with gpt_posterior_settings():
        prediction = _solver_switches() | cholesky_options()
        switches = prediction["fast_computations"]
        above_limit = train_size > prediction["max_cholesky_size"]
        conjugate_gradients = above_limit and switches["solves"]
        mean_solve = (
            "preconditioned conjugate gradients" if conjugate_gradients else "cholesky"
        )
        fast_pred_var = settings.fast_pred_var.on()
        lanczos = (
            fast_pred_var and above_limit and switches["covar_root_decomposition"]
        )
        if not fast_pred_var:
            variance = mean_solve
        elif lanczos:
            rank = settings.max_root_decomposition_size.value()
            variance = f"Lanczos (LOVE) of rank {rank}"
            prediction["max_root_decomposition_size"] = rank
        else:
            variance = "cholesky"
        prediction |= {
            "fast_pred_var": fast_pred_var,
            "mean_solve": mean_solve,
            "variance_method": variance,
        }
        if conjugate_gradients:
            prediction |= {
                "eval_cg_tolerance": settings.eval_cg_tolerance.value(),
                "max_cg_iterations": settings.max_cg_iterations.value(),
                "max_preconditioner_size": settings.max_preconditioner_size.value(),
                "min_preconditioning_size": (
                    settings.min_preconditioning_size.value()
                ),
            }

    return {"dtype": str(dtype), "fit": fit, "prediction": prediction}
