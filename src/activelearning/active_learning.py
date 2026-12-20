import functools
import logging
import time
from collections.abc import Sequence
from dataclasses import replace

from activelearning.acquisition.acquisition import Acquisition
from activelearning.budget.budget import Budget
from activelearning.dataset.dataset import Dataset
from activelearning.logger.logger import Logger
from activelearning.monitoring.diagnostics import (
    docked_chemistry_diagnostics,
    predict_pool,
)
from activelearning.monitoring.diagnostics_config import DiagnosticsConfig
from activelearning.monitoring.orchestration import (
    StageStash,
    collect_round_diagnostics,
    record_completed_round,
    record_finished_stage,
    record_partial_round,
)
from activelearning.oracle.oracle import Oracle
from activelearning.pool_filter import SAPoolFilter
from activelearning.monitoring.profiling import profile_operation
from activelearning.monitoring.resolved_settings import ResolvedSettingsRecorder
from activelearning.monitoring.run_writer import RoundRecord, RunWriter
from activelearning.round_checkpoint import (
    FinishedRound,
    Proposal,
    RoundCheckpoint,
)
from activelearning.runtime import (
    DEFAULT_RUNTIME_CONTEXT,
    RuntimeContext,
    bind_runtime_context,
)
from activelearning.sampler.sampler import Sampler
from activelearning.selector.selector import Selector
from activelearning.surrogate.plotting import PredictionPanel
from activelearning.surrogate.surrogate import MultiFidelitySurrogate, Surrogate
from activelearning.utils.types import (
    Candidate,
    Observation,
    candidate_inputs_match,
    filter_finite_target_observations,
)

_logger = logging.getLogger(__name__)


def _initialize_surrogate_fidelities(
    surrogate: Surrogate,
    oracle: Oracle,
) -> None:
    """Initialize a multi-fidelity surrogate from the oracle's metadata.

    Raises
    ------
    ValueError
        If a multi-fidelity oracle is paired with an unsupported surrogate.
    """
    fidelity_confidences = oracle.get_fidelity_confidences()
    if len(fidelity_confidences) == 1:
        return
    if not isinstance(surrogate, MultiFidelitySurrogate):
        raise ValueError(
            f"{type(surrogate).__name__} does not support multi-fidelity "
            "oracles. Use a MultiFidelitySurrogate implementation."
        )
    surrogate.set_fidelity_confidences(fidelity_confidences)


def active_learning(
    dataset: Dataset,
    surrogate: Surrogate,
    acquisition: Acquisition,
    sampler: Sampler,
    selector: Selector,
    oracle: Oracle,
    budget: Budget,
    runtime_context: RuntimeContext | None = None,
    run_writer: RunWriter | None = None,
    diagnostics_config: DiagnosticsConfig = DiagnosticsConfig(),
    pool_filter: SAPoolFilter | None = None,
    checkpoint: RoundCheckpoint | None = None,
) -> tuple[Dataset, float, int]:
    """Execute the active learning loop with budget constraints.

    Iteratively: (1) fits surrogate on current data, (2) samples candidates,
    (3) selects candidates to label, (4) queries oracle and adds observations.
    Stops when budget is exhausted or no affordable candidates remain.

    Parameters
    ----------
    dataset : Dataset
        Dataset for storing and retrieving observations.
    surrogate : Surrogate
        Surrogate model to fit on observations.
    acquisition : Acquisition
        Acquisition function to score candidate utility.
        Must be compatible with the surrogate (see acquisition.update() docs).
    sampler : Sampler
        Sampler to propose candidate subsets.
    selector : Selector
        Selector to choose final candidates from sampled pool.
    oracle : Oracle
        Oracle instance that handles all fidelity levels internally.
    budget : Budget
        Budget object managing allocation and consumption.
    runtime_context : RuntimeContext, optional
        Shared runtime settings propagated to runtime-aware components. If
        omitted, components fall back to the default context. If the context
        contains a logger, components and the loop can submit live telemetry
        through it.
    run_writer : RunWriter, optional
        Durable structured run writer used to persist run-start metadata,
        completed round records and artifacts, and the final run summary.
        It operates independently of the logger.
    pool_filter : SAPoolFilter, optional
        Removes candidates from the sampled pool before the selector sees it,
        so every selection strategy chooses from the same eligible set. The
        number removed is logged each round. ``None`` selects from the whole
        pool.
    diagnostics_config : DiagnosticsConfig, optional
        Controls optional diagnostic enrichment for configured sinks. Core round
        metrics and profiling remain active when diagnostics are disabled; with
        no logger or run writer, diagnostics are skipped.
    checkpoint : RoundCheckpoint, optional
        Saves every round's progress. If it already holds finished rounds, the
        run continues after them instead of starting over.

    Returns
    -------
    result : tuple[Dataset, float, int]
        Tuple containing:
            - Updated dataset with new observations
            - Total cost incurred across all queries
            - Number of active learning rounds completed

    Notes
    -----
        The loop terminates early if no candidates can be afforded within
        the remaining budget to prevent infinite loops.

        When a round raises, the telemetry it already produced is committed to
        the logger as a partial round and both monitoring sinks are finalized
        before the exception propagates, so a failure late in a long round does
        not discard the work that preceded it.
    """
    resolved_runtime_context = runtime_context or DEFAULT_RUNTIME_CONTEXT
    logger = resolved_runtime_context.logger

    bind_runtime_context(
        [dataset, surrogate, acquisition, sampler, selector, oracle, budget],
        resolved_runtime_context,
    )
    _initialize_surrogate_fidelities(surrogate, oracle)

    initial_budget = budget.available_budget
    num_rounds = 0
    # Held outside the loop so a failed round's completed stage timings are
    # still available to the monitoring sinks while the exception unwinds.
    profiling: dict[str, float] = {}
    # Replaced per round. Declared here so the crash handler below can flush
    # the stages of a round that died, including one that died before the
    # first round began.
    stage_stash: StageStash | None = None
    surrogate_prequential_history: tuple[PredictionPanel, ...] = ()
    diagnostics_enabled = diagnostics_config.enabled and (
        logger is not None or run_writer is not None
    )
    # What each model is built with beyond its config. Part of the run's
    # identity, so it is recorded whether or not diagnostics are on.
    resolved_settings = ResolvedSettingsRecorder(logger, run_writer)

    run_started = time.perf_counter()

    # An AL round is hours of work, so a failure must still commit the telemetry
    # the round produced and finalize both sinks before the exception propagates.
    try:
        # Validate that every reachable round can afford at least one oracle query.
        # Catches misconfigured schedules (e.g. sigmoid with too-slow start) that
        # would silently terminate the experiment.
        budget.validate_schedule(min_query_cost=oracle.get_min_query_cost())
        finished_rounds = [] if checkpoint is None else checkpoint.finished_rounds()
        _start_run_logging(
            run_writer=run_writer,
            dataset=dataset,
            initial_budget=initial_budget,
            completed_rounds=(
                len(finished_rounds)
                if finished_rounds
                or (checkpoint is not None and checkpoint.load_proposal(1) is not None)
                else None
            ),
        )
        # Read once, before the first round, so a missing or malformed file
        # fails now rather than after the first round's hours of docking.
        held_out_sets = tuple(
            spec.load() for spec in diagnostics_config.held_out_sets
        )
        # Every candidate sent to the oracle, whatever came back. The dataset
        # cannot stand in for this: a query that returns no usable label is
        # dropped before the dataset sees it, so without this list a failed
        # query stays as attractive to the selector as it was the first time
        # and is retried, at full price, for the same failure, every round.
        attempted_candidates: list[Candidate] = []

        for finished in finished_rounds:
            attempted_candidates.extend(finished.selected)
            dataset.add_observations(finished.observations)
            budget.consume(finished.cost)
            sampler.set_resume_state(finished.sampler_state)
            surrogate_prequential_history = finished.prequential_history
            num_rounds += 1
        if finished_rounds:
            _logger.info(
                "Continuing after %d finished round(s): %d observations, budget %.6g left.",
                num_rounds,
                len(dataset.get_observations_iterable()),
                budget.available_budget,
            )

        rounds_before_start = num_rounds
        per_run_cap = None if checkpoint is None else checkpoint.max_rounds_per_run
        while budget.available_budget > 0 and (
            budget.max_rounds is None or num_rounds < budget.max_rounds
        ):
            if per_run_cap is not None and num_rounds - rounds_before_start >= per_run_cap:
                _logger.info(
                    "Stopping after %d round(s) in this run (checkpoint.max_rounds_per_run); "
                    "start the same command again to continue from round %d.",
                    per_run_cap,
                    num_rounds + 1,
                )
                break
            round_started = time.perf_counter()
            profiling = {}
            # Diagnostics drained as stages finish, merged into this round's
            # record at the end. The durable copy is written per stage, so a
            # later failure -- including a kill the handler cannot catch --
            # cannot undo a stage that completed.
            stage_stash = StageStash()
            stage_kwargs = {
                "round_index": num_rounds + 1,
                "run_writer": run_writer,
                "stash": stage_stash,
                "enabled": diagnostics_enabled,
                "include_figures": (
                    (num_rounds + 1) % diagnostics_config.figure_interval == 0
                ),
                "max_points": diagnostics_config.max_points,
            }

            # Call once per round so all consumers share the same consistent epoch view.
            # Implementations must guarantee the returned iterable supports multiple
            # iterations with the same sequence (see Dataset.get_observations_iterable).
            with profile_operation(profiling, "dataset/get_observations"):
                observations = list(dataset.get_observations_iterable())

            # Dispatch surrogate update based on its declared strategy:
            # - updates_from_latest() True  -> incremental update on new observations only
            # - updates_from_latest() False -> full refit using the shared round iterable,
            #   guaranteeing the surrogate sees the same consistent data as acquisition/sampler.
            if surrogate.updates_from_latest():
                with profile_operation(profiling, "surrogate/update"):
                    surrogate.update(dataset.get_latest_observations_iterable())
            else:
                with profile_operation(profiling, "surrogate/fit"):
                    surrogate.fit(observations)
            profiling.update(surrogate.get_fit_profiling())
            resolved_settings.record(
                "surrogate", surrogate, round_index=num_rounds + 1
            )
            # The fit is done: its hyperparameters, the training set it chose
            # and how long it took are safe from here on.
            record_finished_stage(
                stage="surrogate_fit",
                component_name="surrogate",
                component=surrogate,
                metrics=dict(surrogate.get_fit_profiling()),
                **stage_kwargs,
            )

            # Only couple the acquisition to the surrogate once it has been fitted.
            # Before fitting, acquisition falls back to its unfitted behaviour (e.g.
            # returning zero scores), enabling random candidate selection on cold start.
            if surrogate.is_fitted():
                with profile_operation(profiling, "acquisition/update"):
                    acquisition.update(surrogate, observations)
                resolved_settings.record(
                    "acquisition", acquisition, round_index=num_rounds + 1
                )
                # What the update drew at random (GIBBON's max values) is kept
                # nowhere else, so it is saved now, before the hours that follow.
                if run_writer is not None:
                    try:
                        run_writer.record_acquisition_state(
                            round_index=num_rounds + 1,
                            state=acquisition.get_state_dict(),
                        )
                    except Exception:
                        _logger.warning(
                            "Round %d: could not save the acquisition state.",
                            num_rounds + 1,
                            exc_info=True,
                        )

            # A sampler that builds its model inside sample() reports it from
            # there, before training starts.
            sampler.settings_listener = functools.partial(
                resolved_settings.record,
                "sampler",
                sampler,
                round_index=num_rounds + 1,
            )
            # Set when an earlier start of this run got as far as selecting this
            # round's molecules; the round then goes straight to the oracle.
            proposal = (
                None if checkpoint is None else checkpoint.load_proposal(num_rounds + 1)
            )
            if proposal is None:
                # Let the sampler build its candidate pool from the current
                # acquisition, observations, and oracle cost model.
                with profile_operation(profiling, "sampler/sample"):
                    samples = sampler.sample(
                        acquisition=acquisition,
                        observations=observations,
                        cost_fn=oracle.get_costs,
                    )
                # Policy training and generation are done: the longest stage of
                # the round before docking, and every per-step figure it produced.
                record_finished_stage(
                    stage="sampler",
                    component_name="sampler",
                    component=sampler,
                    **stage_kwargs,
                )
            else:
                _logger.info(
                    "Round %d: continuing with the saved pool and selection.",
                    num_rounds + 1,
                )
                samples = proposal.proposed
                sampler.set_resume_state(proposal.sampler_state)

            # Remove ineligible candidates before ANY selection strategy runs,
            # so the constraint does not depend on how the selector ranks. The
            # run's sampled_candidates record below is the filtered pool too,
            # so the selector's recorded indices index that list. The full pool
            # and who passed are kept for the run writer's scored CSV.
            proposed_samples = samples
            passed_pool_filter: tuple[bool, ...] | None = None
            num_proposed = len(samples)
            num_filtered_out: int | None = None
            if pool_filter is not None:
                with profile_operation(profiling, "pool_filter/filter"):
                    filtered = pool_filter(samples)
                samples = filtered.kept
                passed_pool_filter = filtered.passed
                num_filtered_out = filtered.removed
                _logger.info(
                    "Pool filter (SA < %s) removed %d/%d candidate(s); %d remain.",
                    pool_filter.sa_threshold,
                    num_filtered_out,
                    num_proposed,
                    len(samples),
                )
                if not samples:
                    _logger.warning(
                        "Pool filter removed every candidate; the round will "
                        "select nothing and the run will stop."
                    )

            # Get the current round budget and pass the same oracle cost model to
            # the selector for ranking/filtering.
            with profile_operation(profiling, "budget/get_round_budget"):
                round_budget = budget.get_round_budget(num_rounds)

            if proposal is None:
                with profile_operation(profiling, "selector/select"):
                    selected_samples = list(
                        selector(
                            samples,
                            acquisition=acquisition,
                            cost_fn=oracle.get_costs,
                            round_budget=round_budget,
                            # The same list the surrogate was fitted on, so a
                            # selector that skips already-observed candidates reads
                            # exactly the labels the dataset holds this round.
                            observations=observations,
                            attempted=attempted_candidates,
                        )
                    )
                # Keep the selector's per-candidate scores for this round's record
                # so the run writer can persist them and diagnostics can summarize
                # them.
                score_drain = getattr(selector, "drain_selection_scores", None)
                selection_scores = score_drain() if callable(score_drain) else None
                # How much of the pool the selector refused because it had already
                # been queried. Worth a series of its own: it rises exactly when
                # the sampler starts re-proposing what it has already been
                # rewarded for, which a count of selected candidates cannot show.
                excluded_drain = getattr(selector, "drain_excluded_count", None)
                num_already_queried = (
                    excluded_drain() if callable(excluded_drain) else None
                )
            else:
                selected_samples = list(proposal.selected)
                selection_scores = proposal.selection_scores
                num_already_queried = proposal.num_already_queried

            # No candidates selected for this round; terminate to avoid stalling.
            if not selected_samples:
                break

            # What fraction of the molecules this round is about to spend its
            # whole budget docking are valid and synthesizable. Computed before
            # the oracle runs, on the selection itself, because that is the set
            # the budget buys -- the failures the oracle returns are a separate
            # question, answerable afterwards from the saved SMILES.
            docked_chemistry: dict[str, float] = {}
            if diagnostics_config.docked_sa_threshold is not None:
                with profile_operation(profiling, "diagnostics/docked_chemistry"):
                    docked_chemistry = docked_chemistry_diagnostics(
                        selected_samples,
                        sa_threshold=diagnostics_config.docked_sa_threshold,
                    )

            # Query oracle to obtain total cost for the samples.
            with profile_operation(profiling, "oracle/get_costs"):
                costs = oracle.get_costs(selected_samples)
            total_cost = sum(costs)

            # Check if we can afford this query before consuming budget.
            with profile_operation(profiling, "budget/can_afford"):
                can_afford = budget.can_afford(total_cost)
            if not can_afford:
                # Budget exhausted - stop iteration.
                break

            if checkpoint is not None and proposal is None:
                checkpoint.save_proposal(
                    num_rounds + 1,
                    Proposal(
                        proposed=list(proposed_samples),
                        selected=selected_samples,
                        selection_scores=selection_scores,
                        num_already_queried=num_already_queried,
                        sampler_state=sampler.get_resume_state(),
                    ),
                )

            # Consume budget and query oracle for new observations.
            # Filter out any observations with invalid targets (None, NaN, or infinite)
            # before adding to the dataset.
            # Budget is consumed regardless: a failed evaluation still costs compute time.
            with profile_operation(profiling, "budget/consume"):
                budget.consume(total_cost)

            with profile_operation(profiling, "oracle/query"):
                new_observations = (
                    list(oracle.query(selected_samples))
                    if checkpoint is None
                    else checkpoint.query(oracle, num_rounds + 1, selected_samples)
                )
            # Recorded before the results are validated or filtered: the price
            # was paid for every one of these, so none of them should be
            # queried again, least of all the ones that failed.
            attempted_candidates.extend(selected_samples)
            _validate_oracle_results(selected_samples, new_observations)

            # The measurements themselves, written before anything else can
            # fail: docking is most of a round's wall time and cannot be redone
            # cheaply.
            record_finished_stage(
                stage="oracle_query",
                component_name="oracle",
                component=oracle,
                observations=new_observations,
                **stage_kwargs,
            )

            with profile_operation(profiling, "oracle/filter_observations"):
                valid_observations = filter_finite_target_observations(new_observations)
            num_dropped = len(new_observations) - len(valid_observations)
            if num_dropped > 0:
                _logger.warning(
                    "Dropped %d/%d oracle observation(s) with invalid targets "
                    "(None, NaN, or infinite). Budget was already consumed.",
                    num_dropped,
                    len(new_observations),
                )

            with profile_operation(profiling, "dataset/add_observations"):
                # The dataset's copies say which round they came from, for a
                # surrogate that treats the rounds apart from the initial data.
                labelled_observations = [
                    replace(
                        observation,
                        metadata={
                            **(observation.metadata or {}),
                            "al_round": num_rounds + 1,
                        },
                    )
                    for observation in valid_observations
                ]
                dataset.add_observations(labelled_observations)
            observations_after = list(dataset.get_observations_iterable())
            total_observations = len(observations_after)

            num_rounds += 1
            metrics: dict[str, int | float] = {
                "active_learning/round": num_rounds,
                # What the sampler produced, before any pool filter.
                "active_learning/samples/proposed": num_proposed,
                **(
                    {
                        "active_learning/samples/filtered_out": num_filtered_out,
                        "active_learning/samples/filtered_out_rate": (
                            num_filtered_out / num_proposed if num_proposed else 0.0
                        ),
                        "active_learning/samples/eligible": len(samples),
                    }
                    if num_filtered_out is not None
                    else {}
                ),
                "active_learning/samples/selected": len(selected_samples),
                # A rate beside the count, so the series is readable when the
                # pool size is not held fixed.
                **(
                    {
                        "active_learning/samples/already_queried": (
                            num_already_queried
                        ),
                        "active_learning/samples/already_queried_rate": (
                            num_already_queried / len(samples) if samples else 0.0
                        ),
                    }
                    if num_already_queried is not None
                    else {}
                ),
                "active_learning/observations/new": len(valid_observations),
                "active_learning/observations/dropped": num_dropped,
                "active_learning/observations/total": total_observations,
                "active_learning/cost/round": total_cost,
                "active_learning/cost/cumulative": initial_budget
                - budget.available_budget,
                "active_learning/budget/round": round_budget,
                "active_learning/budget/remaining": budget.available_budget,
                # The run's whole budget, repeated every round. Constant by
                # construction, but without it a chart of cost or remaining
                # budget has no scale, and the runs table cannot be sorted or
                # filtered by how much a run was allowed to spend.
                "active_learning/budget/total": initial_budget,
                "active_learning/budget/spent_fraction": (
                    (initial_budget - budget.available_budget) / initial_budget
                    if initial_budget > 0
                    else 0.0
                ),
                # Core metrics rather than diagnostics: these describe what the
                # budget was spent on, and a round that cannot say that has not
                # recorded its own result. Empty unless configured.
                **docked_chemistry,
            }

            # What the surrogate predicted for every proposed molecule, the
            # filtered-out ones included, for the round's scored_samples.csv:
            # the posterior the acquisition was computed from. Only when a
            # writer will persist them, because this is a second pass over the
            # pool and nothing else reads it.
            sampled_means: list[float] | None = None
            sampled_stds: list[float] | None = None
            # The TOTAL sd as well. `sampled_stds` is the LATENT one, which
            # is what GIBBON consumed; residual calibration has to divide by
            # the total one, and it cannot be recovered afterwards because the
            # two differ by the fitted noise, which moves every round. The
            # second posterior call rides on the encode this pass already paid
            # for.
            sampled_total_stds: list[float] | None = None
            if getattr(run_writer, "write_sample_scores", False):
                with profile_operation(profiling, "surrogate/predict_pool"):
                    pool_predictions = predict_pool(surrogate, proposed_samples)
                if pool_predictions is None:
                    _logger.warning(
                        "Round %d: the surrogate could not predict the sampled "
                        "pool, so scored_samples.csv has no gp_mean column.",
                        num_rounds,
                    )
                else:
                    (
                        sampled_means,
                        sampled_stds,
                        sampled_total_stds,
                    ) = pool_predictions
                    # A sampling surrogate keeps the draws behind these columns;
                    # they exist only in memory, so they are written now.
                    for saver_name in ("save_pool_samples", "save_pool_pprop_samples"):
                        save_samples = getattr(surrogate, saver_name, None)
                        if callable(save_samples):
                            save_samples(proposed_samples, num_rounds)

            # The log acquisition of the same molecules, for the same file.
            # Scored after selection and apart from it, so the molecules the
            # filter removed can never be selected.
            pool_log_scores: list[float] | None = None
            if (
                getattr(run_writer, "write_sample_scores", False)
                and selection_scores is not None
            ):
                with profile_operation(profiling, "acquisition/log_score_pool"):
                    try:
                        pool_log_scores = acquisition.log_score(proposed_samples)
                    except Exception:
                        # The docking is already paid for: losing this column
                        # must not lose the round.
                        _logger.warning(
                            "Round %d: could not compute log acquisition scores, "
                            "so scored_samples.csv has none.",
                            num_rounds,
                            exc_info=True,
                        )

            preliminary_record = RoundRecord(
                round_index=num_rounds,
                observations_before=observations,
                observations_after=observations_after,
                sampled_candidates=samples,
                selected_candidates=selected_samples,
                selected_costs=costs,
                queried_observations=new_observations,
                valid_observations=valid_observations,
                round_budget=round_budget,
                initial_budget=initial_budget,
                cumulative_cost=initial_budget - budget.available_budget,
                remaining_budget=budget.available_budget,
                metrics=metrics,
                profiling=profiling,
                diagnostics={},
                selection_scores=selection_scores,
                proposed_candidates=proposed_samples,
                passed_pool_filter=passed_pool_filter,
                log_scores=pool_log_scores,
                log_score_column=getattr(
                    acquisition, "log_score_column", "log_acquisition"
                ),
                sampled_means=sampled_means,
                sampled_stds=sampled_stds,
                sampled_total_stds=sampled_total_stds,
            )
            with profile_operation(profiling, "diagnostics/total"):
                (
                    diagnostic_metrics,
                    diagnostic_figures,
                    surrogate_prequential_history,
                ) = collect_round_diagnostics(
                    record=preliminary_record,
                    surrogate=surrogate,
                    acquisition=acquisition,
                    sampler=sampler,
                    selector=selector,
                    oracle=oracle,
                    dataset=dataset,
                    budget=budget,
                    enabled=diagnostics_enabled,
                    include_figures=(
                        num_rounds % diagnostics_config.figure_interval == 0
                    ),
                    max_points=diagnostics_config.max_points,
                    prequential_history=surrogate_prequential_history,
                    held_out_sets=held_out_sets,
                    stage_stash=stage_stash,
                )
            profiling["profiling/round/total_s"] = time.perf_counter() - round_started
            record = replace(
                preliminary_record,
                profiling=dict(profiling),
                diagnostics=diagnostic_metrics,
            )

            record_completed_round(
                logger=logger,
                run_writer=run_writer,
                record=record,
                figures=diagnostic_figures,
            )
            # Last: from here on a restart skips this round.
            if checkpoint is not None:
                checkpoint.finish_round(
                    num_rounds,
                    FinishedRound(
                        selected=selected_samples,
                        observations=labelled_observations,
                        cost=total_cost,
                        sampler_state=sampler.get_resume_state(),
                        prequential_history=surrogate_prequential_history,
                    ),
                )
    except BaseException:
        # BaseException, not Exception: reaching the Slurm wall clock arrives as
        # a KeyboardInterrupt via scripts/run_with_sigterm_flush.py.
        record_partial_round(
            logger=logger,
            round_index=num_rounds + 1,
            profiling=profiling,
            stage_stash=stage_stash,
            enabled=diagnostics_enabled,
            max_points=diagnostics_config.max_points,
            dataset=dataset,
            surrogate=surrogate,
            acquisition=acquisition,
            sampler=sampler,
            selector=selector,
            oracle=oracle,
            budget=budget,
        )
        raise
    finally:
        _finish_run_logging(
            logger=logger,
            run_writer=run_writer,
            num_rounds=num_rounds,
            total_cost=initial_budget - budget.available_budget,
            budget_remaining=budget.available_budget,
            elapsed_time_s=time.perf_counter() - run_started,
            num_observations=len(dataset.get_observations_iterable()),
        )

    return dataset, initial_budget - budget.available_budget, num_rounds


def _start_run_logging(
    *,
    run_writer: RunWriter | None,
    dataset: Dataset,
    initial_budget: float,
    completed_rounds: int | None = None,
) -> None:
    """Write run-start artifacts when a run writer is configured.

    ``completed_rounds`` is ``None`` for a new run, and otherwise how many
    rounds of the run being continued are finished.
    """
    if run_writer is None:
        return

    metadata = {
        "initial_budget": initial_budget,
        "initial_data": {
            "initial_observations": list(dataset.get_observations_iterable())
        },
    }
    if completed_rounds is None:
        run_writer.start_run(metadata)
    else:
        run_writer.resume_run(metadata, completed_rounds=completed_rounds)


def _validate_oracle_results(
    candidates: Sequence[Candidate],
    observations: Sequence[Observation],
) -> None:
    """Validate positional correspondence between oracle inputs and outputs."""
    if len(candidates) != len(observations):
        raise ValueError(
            "Oracle must return one observation for each selected candidate."
        )
    for candidate, observation in zip(candidates, observations):
        if not isinstance(observation, Observation):
            raise ValueError("Oracle must return Observation objects.")
        if candidate.fidelity != observation.fidelity:
            raise ValueError("Oracle observations must preserve candidate fidelity.")
        if candidate_inputs_match(candidate, observation) is False:
            raise ValueError(
                "Oracle observations must preserve candidate input identity."
            )


def _finish_run_logging(
    *,
    logger: Logger | None,
    run_writer: RunWriter | None,
    num_rounds: int,
    total_cost: float,
    budget_remaining: float,
    elapsed_time_s: float,
    num_observations: int,
) -> None:
    """Finalize the configured monitoring sinks."""
    summary = {
        "num_rounds": num_rounds,
        "total_cost": total_cost,
        "budget_remaining": budget_remaining,
        "elapsed_time_s": elapsed_time_s,
        "num_observations": num_observations,
    }
    try:
        if run_writer is not None:
            run_writer.end_run(summary)
    finally:
        if logger is not None:
            logger.end()
