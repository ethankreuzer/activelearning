"""Refuse a config that holds a setting nothing reads.

The config models ignore keys they do not declare, so a misspelled setting was
dropped without a word: the run used the default, while the logged raw config
still showed the misspelled key as if it had applied. Job 26236119 ran seven
hours on the wrong archive through ``dataset.path``.

The check compares the merged config with the validated model built from it,
key by key, so it covers every section -- including ones added later -- without
each model having to forbid extras itself. Two kinds of unread key are allowed:

* a helper that some other value interpolates, such as ``run_name``;
* a leftover of a replaced section. An override that changes a section's
  ``type`` merges onto the old type's keys, as in
  ``oracle={type: ConstantOracle, ...}`` over a DOCK3 oracle. Those keys are
  removed from the config, so what is logged is only what is read, and reported.
  A key set while the section already had its final type is never a leftover.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator, Sequence
from typing import Any

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel

_INTERPOLATION = re.compile(r"\$\{([^{}:$]+)\}")

_Path = tuple[Any, ...]


class UnknownSettingError(ValueError):
    """The config holds a setting that nothing reads."""


def check_unknown_settings(
    layers: Sequence[DictConfig],
    raw_cfg: DictConfig,
    cfg: BaseModel,
) -> list[str]:
    """Raise on unread settings, and strip those a type change left behind.

    Parameters
    ----------
    layers : Sequence[DictConfig]
        The config files and then the overrides, in the order they were merged.
    raw_cfg : DictConfig
        Their merge. Leftovers of replaced sections are deleted from it.
    cfg : BaseModel
        The validated model built from ``raw_cfg``.

    Returns
    -------
    list[str]
        The dotted paths deleted as leftovers.

    Raises
    ------
    UnknownSettingError
        If any other setting is read by nothing.
    """
    resolved = OmegaConf.to_container(raw_cfg, resolve=True)
    referenced = set(_interpolation_targets(OmegaConf.to_container(raw_cfg)))
    trees = [OmegaConf.to_container(layer) for layer in layers]

    unknown: list[_Path] = []
    leftovers: list[_Path] = []
    for path in _unread_paths(resolved, cfg, ()):
        if _is_referenced(path, referenced):
            continue
        if _left_by_a_type_change(path, layers, trees, resolved):
            leftovers.append(path)
        else:
            unknown.append(path)

    if unknown:
        names = ", ".join(sorted(_dotted(path) for path in unknown))
        raise UnknownSettingError(
            f"Unknown setting(s): {names}. Nothing reads them, so the run would "
            "not do what the config says. Fix the spelling or remove them."
        )
    for path in leftovers:
        node = raw_cfg
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]
    return sorted(_dotted(path) for path in leftovers)


def _declared_fields(section: Any) -> set[str] | None:
    """Return the keys a validated section reads, or ``None`` if it is neither
    a pydantic model nor a dataclass.
    """
    if isinstance(section, BaseModel):
        return set(type(section).model_fields)
    if dataclasses.is_dataclass(section) and not isinstance(section, type):
        return {field.name for field in dataclasses.fields(section) if field.init}
    return None


def _unread_paths(raw: Any, validated: Any, prefix: _Path) -> Iterator[_Path]:
    """Yield the paths in ``raw`` that ``validated`` has no field for."""
    fields = _declared_fields(validated)
    if isinstance(raw, dict) and fields is not None:
        if (
            isinstance(validated, BaseModel)
            and validated.model_config.get("extra") == "allow"
        ):
            return
        for key, value in raw.items():
            if key not in fields:
                yield (*prefix, key)
            else:
                yield from _unread_paths(
                    value, getattr(validated, key), (*prefix, key)
                )
    elif isinstance(raw, dict) and isinstance(validated, dict):
        # A free-form mapping: its keys are data, but its values may hold models.
        by_name = {str(key): value for key, value in validated.items()}
        for key, value in raw.items():
            yield from _unread_paths(value, by_name.get(str(key)), (*prefix, key))
    elif isinstance(raw, list) and isinstance(validated, (list, tuple)):
        for index, (value, item) in enumerate(zip(raw, validated)):
            yield from _unread_paths(value, item, (*prefix, index))


def _interpolation_targets(value: Any) -> Iterator[str]:
    """Yield every path some string in the unresolved config interpolates."""
    if isinstance(value, dict):
        for child in value.values():
            yield from _interpolation_targets(child)
    elif isinstance(value, list):
        for child in value:
            yield from _interpolation_targets(child)
    elif isinstance(value, str):
        yield from _INTERPOLATION.findall(value)


def _is_referenced(path: _Path, targets: set[str]) -> bool:
    """Return whether the key, or something inside it, is interpolated."""
    dotted = ".".join(str(key) for key in path)
    return any(
        target == dotted or target.startswith(f"{dotted}.") for target in targets
    )


def _lookup(tree: Any, path: _Path) -> tuple[bool, Any]:
    """Return whether ``path`` exists in a plain config tree, and its value."""
    for key in path:
        if isinstance(tree, dict) and key in tree:
            tree = tree[key]
        elif isinstance(tree, list) and isinstance(key, int) and key < len(tree):
            tree = tree[key]
        else:
            return False, None
    return True, tree


def _section_type(tree: Any, path: _Path) -> Any:
    """Return the ``type`` of the mapping at ``path``, if it declares one."""
    found, section = _lookup(tree, path)
    return section.get("type") if found and isinstance(section, dict) else None


def _left_by_a_type_change(
    path: _Path,
    layers: Sequence[DictConfig],
    trees: Sequence[Any],
    final: Any,
) -> bool:
    """Return whether every layer setting ``path`` did so under another type."""
    setters = [index for index, tree in enumerate(trees) if _lookup(tree, path)[0]]
    for index in setters:
        merged = OmegaConf.to_container(OmegaConf.merge(*layers[: index + 1]))
        under_another_type = False
        for depth in range(1, len(path)):
            declared = _section_type(merged, path[:depth])
            if declared is not None and declared != _section_type(final, path[:depth]):
                under_another_type = True
                break
        if not under_another_type:
            return False
    return bool(setters)


def _dotted(path: _Path) -> str:
    """Return a path as ``a.b[0].c``."""
    text = ""
    for key in path:
        if isinstance(key, int):
            text += f"[{key}]"
        else:
            text += f".{key}" if text else str(key)
    return text
