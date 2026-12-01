"""Task-family registry facade backed by ``minibench.tasks``."""
from __future__ import annotations

from minibench.core.task import BenchmarkTask
from minibench.tasks import (
    TASK_REGISTRY,
    canonical_family_name,
    get_task,
    list_task_families,
    list_tasks,
    register_task,
    unregister_task,
)

# Backwards-compatible aliases
TaskFamilySpec = BenchmarkTask
TASK_FAMILIES = TASK_REGISTRY


def get_task_family_spec(family: str) -> BenchmarkTask:
    return get_task(family)


__all__ = [
    "BenchmarkTask",
    "TASK_FAMILIES",
    "TASK_REGISTRY",
    "TaskFamilySpec",
    "canonical_family_name",
    "get_task",
    "get_task_family_spec",
    "list_task_families",
    "list_tasks",
    "register_task",
    "unregister_task",
]
