"""Declarative task registry and plugin discovery for MiniBench.

To add a new benchmark task family:
1. Subclass :class:`minibench.core.task.BenchmarkTask`.
2. Declare capability flags (``direct``, ``rules``, ``history``, ``multimodal``, ...).
3. Decorate the class with ``@register_task`` (or call ``register_task(cls)``).
"""
from __future__ import annotations

from typing import TypeVar

from minibench.core.task import BenchmarkTask

T = TypeVar("T", bound=type[BenchmarkTask])

TASK_REGISTRY: dict[str, type[BenchmarkTask]] = {}
_BUILTINS_LOADED = False


def register_task(cls: T) -> T:
    """Register a :class:`BenchmarkTask` subclass under its ``family`` name."""
    if not isinstance(cls, type) or not issubclass(cls, BenchmarkTask):
        raise TypeError(f"Expected a BenchmarkTask subclass, got {cls!r}")
    family = getattr(cls, "family", "")
    if not isinstance(family, str) or not family.strip():
        raise ValueError(f"{cls.__name__} must declare a non-empty string 'family'")
    TASK_REGISTRY[family] = cls
    return cls


def unregister_task(family: str) -> None:
    """Remove a registered task family (useful for isolated tests/plugins)."""
    TASK_REGISTRY.pop(family, None)


def _ensure_builtins_loaded() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    # Import built-in task modules so their @register_task decorators execute.
    from minibench.tasks import mahjong, one_stroke, xiangqi, zebra  # noqa: F401


def canonical_family_name(family: str) -> str:
    """Resolve a family name, tolerating underscore/hyphen aliases when unambiguous."""
    _ensure_builtins_loaded()
    if family in TASK_REGISTRY:
        return family
    hyphen = family.replace("_", "-")
    if hyphen in TASK_REGISTRY:
        return hyphen
    underscore = family.replace("-", "_")
    if underscore in TASK_REGISTRY:
        return underscore
    choices = ", ".join(sorted(TASK_REGISTRY))
    raise ValueError(f"unknown task family {family!r}; choose one of: {choices}")


def get_task(family: str) -> BenchmarkTask:
    """Instantiate and return the registered :class:`BenchmarkTask` adapter."""
    name = canonical_family_name(family)
    return TASK_REGISTRY[name]()


def list_task_families() -> tuple[str, ...]:
    """Return sorted registered task family names."""
    _ensure_builtins_loaded()
    return tuple(sorted(TASK_REGISTRY))


def list_tasks() -> list[BenchmarkTask]:
    """Instantiate all registered tasks in sorted family order."""
    return [get_task(family) for family in list_task_families()]


__all__ = [
    "BenchmarkTask",
    "TASK_REGISTRY",
    "canonical_family_name",
    "get_task",
    "list_task_families",
    "list_tasks",
    "register_task",
    "unregister_task",
]
