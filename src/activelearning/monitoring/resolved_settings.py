"""Record the settings each model was actually built with.

The config recorded at startup holds every setting a user can set. What the built
objects use beyond that -- library defaults, constants in the code, checkpoint
revisions -- exists only once they are built, so each component describes itself
through ``get_resolved_settings()`` and this sends the description to the
tracking backend and the run folder.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from activelearning.logger.logger import Logger
    from activelearning.monitoring.run_writer import RunWriter

_logger = logging.getLogger(__name__)


class ResolvedSettingsRecorder:
    """Log each component's settings once, and again only if they change.

    The first record of a component is the tracker's config entry
    ``resolved_<component>``. A later round whose settings differ adds
    ``resolved_<component>_changed_round_NNNN``, holding the top-level sections
    that differ. Every entry has its own key because a tracker's config does not
    allow a key to be given a second value.

    Parameters
    ----------
    logger : Logger or None
        The tracking backend.
    run_writer : RunWriter or None
        The durable run folder, which gets the full settings each time.
    """

    def __init__(self, logger: Logger | None, run_writer: RunWriter | None) -> None:
        self._logger = logger
        self._run_writer = run_writer
        self._latest: dict[str, dict[str, Any]] = {}

    def record(self, component: str, source: object, *, round_index: int) -> None:
        """Read ``source``'s settings and record them if they are new.

        A component without ``get_resolved_settings``, or one that returns
        nothing, is skipped. A failure is logged and never stops the run.

        Parameters
        ----------
        component : str
            ``"surrogate"``, ``"acquisition"`` or ``"sampler"``.
        source : object
            The component.
        round_index : int
            The one-based round the component is being used in.
        """
        describe = getattr(source, "get_resolved_settings", None)
        if not callable(describe):
            return
        try:
            described = describe()
            if not isinstance(described, dict) or not described:
                return
            # So the record, and the comparison below, hold exactly what a
            # JSON-backed tracker will.
            settings = _json_safe(described)
            previous = self._latest.get(component)
            if settings == previous:
                return
            if self._run_writer is not None:
                self._run_writer.record_resolved_settings(
                    component=component,
                    round_index=round_index,
                    settings=settings,
                )
            if self._logger is not None:
                if previous is None:
                    entry = {f"resolved_{component}": settings}
                else:
                    key = f"resolved_{component}_changed_round_{round_index:04d}"
                    entry = {key: _changed_sections(previous, settings)}
                self._logger.log_config(entry)
            self._latest[component] = settings
        except Exception:
            _logger.warning(
                "Round %d: could not record the %s's resolved settings.",
                round_index,
                component,
                exc_info=True,
            )


def _json_safe(value: Any) -> Any:
    """Return ``value`` as plain JSON data, writing out anything JSON cannot hold.

    One odd value, such as an infinite bound or an object in a library's config,
    must not cost the whole record.
    """
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _changed_sections(
    previous: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    """Return the top-level entries that differ, ``None`` for removed ones."""
    return {
        key: current.get(key)
        for key in sorted(previous.keys() | current.keys())
        if previous.get(key) != current.get(key)
    }
