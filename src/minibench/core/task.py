"""Declarative benchmark task protocol and capability metadata.

Every benchmark task family subclasses :class:`BenchmarkTask`, declares its
capability flags (``direct``, ``rules``, ``history``, ``multimodal``, etc.),
and registers itself via ``@register_task``. The unified runner, config
validator, checkpoint engine, and CLI operate solely on this interface with
zero task-name branching.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from minibench.core.agent import Agent
from minibench.core.metrics import summary_metrics_line

WorkKey = tuple[str, str]
WorkItemStartCallback = Callable[[WorkKey], None]
ResultCallback = Callable[[Any], None]


@dataclass(frozen=True)
class TaskCapabilities:
    """Declarative capability flags describing what a task family supports."""

    direct: bool = True
    rules: bool = False
    history: bool = False
    multimodal: bool = False
    resumable: bool = True
    frozen_selection: bool = False
    external_engine: bool = False

    @property
    def dimensions(self) -> tuple[str, ...]:
        dims: list[str] = []
        if self.direct:
            dims.append("D")
        if self.rules:
            dims.append("R")
        if self.history:
            dims.append("H")
        if self.multimodal:
            dims.append("V")
        return tuple(dims)

    def to_dict(self) -> dict[str, Any]:
        return {
            "direct": self.direct,
            "rules": self.rules,
            "history": self.history,
            "multimodal": self.multimodal,
            "resumable": self.resumable,
            "frozen_selection": self.frozen_selection,
            "external_engine": self.external_engine,
            "dimensions": list(self.dimensions),
        }


def extract_task_id(task: Any) -> str:
    """Extract canonical task identifier from either a dataclass or dict task."""
    if isinstance(task, Mapping):
        value = task.get("id")
    else:
        value = getattr(task, "id", None)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Task object lacks a non-empty string 'id': {task!r}")
    return value


def select_tasks_by_ids(tasks: list[Any], task_ids: Sequence[str]) -> list[Any]:
    """Filter tasks by explicit task IDs, raising if any requested ID is missing."""
    if not task_ids:
        return tasks
    wanted = set(task_ids)
    selected = [task for task in tasks if extract_task_id(task) in wanted]
    missing = wanted - {extract_task_id(task) for task in selected}
    if missing:
        raise ValueError(f"unknown task id(s): {', '.join(sorted(missing))}")
    return selected


class BenchmarkTask(ABC):
    """Unified declarative interface for all MiniBench task families.

    Subclasses set metadata and capability booleans directly on the class
    (e.g. ``history = True``, ``multimodal = True``) and implement the core
    evaluation hooks. Core runner, config validation, checkpointing, and CLI
    assemble everything from these attributes without branching on task names.
    """

    family: str = ""
    game: str = ""
    default_data_path: Path = Path()
    system_prompt: str | None = None
    description: str = ""

    # Declarative capability flags (override on subclasses as needed)
    direct: bool = True
    rules: bool = False
    history: bool = False
    multimodal: bool = False
    resumable: bool = True
    frozen_selection: bool = False
    external_engine: bool = False

    # Extra artifact filenames this task may create inside run_dir (for resume checks)
    extra_allowed_artifacts: frozenset[str] = frozenset()

    def __init__(self) -> None:
        if not self.family:
            raise ValueError(f"{type(self).__name__} must define a non-empty 'family'")
        if not self.game:
            self.game = self.family.split("-", 1)[0].split("_", 1)[0]

    @property
    def capabilities(self) -> TaskCapabilities:
        return TaskCapabilities(
            direct=bool(self.direct),
            rules=bool(self.rules),
            history=bool(self.history),
            multimodal=bool(self.multimodal),
            resumable=bool(self.resumable),
            frozen_selection=bool(self.frozen_selection),
            external_engine=bool(self.external_engine),
        )

    @property
    def default_path(self) -> Path:
        """Alias retained for compatibility with TaskFamilySpec consumers."""
        return self.default_data_path

    def run_name_prefix(self) -> str:
        return self.family.replace("_", "-")

    # ------------------------------------------------------------------
    # Dynamic capability checks for a specific run configuration
    # ------------------------------------------------------------------
    def requires_vision(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        """Return True if this concrete run will send image attachments."""
        return bool(self.multimodal)

    def requires_message_history(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        """Return True if this concrete run requires multi-turn message history."""
        return bool(self.history)

    # ------------------------------------------------------------------
    # Config validation & task selection
    # ------------------------------------------------------------------
    def validate_evaluation_config(
        self,
        evaluation_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate and normalize the ``evaluation`` mapping for this task."""
        if not isinstance(evaluation_config, Mapping):
            raise ValueError(f"{self.family}: evaluation must be a mapping")
        return dict(evaluation_config)

    @abstractmethod
    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        """Load task records from ``path`` (or ``self.default_data_path``)."""

    def select_tasks(
        self,
        tasks: list[Any],
        task_config: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
        data_path: Path,
    ) -> list[Any]:
        """Apply selection, ID filtering, sampling, and limit to loaded tasks."""
        if task_config.get("selection") is not None and not self.frozen_selection:
            raise ValueError(
                f"task.selection is not supported by task family {self.family!r}"
            )
        selected = select_tasks_by_ids(tasks, task_config.get("task_ids") or [])
        sampling = task_config.get("sampling") or {}
        if sampling.get("enabled"):
            selected = self.sample_tasks(
                selected,
                count=int(sampling["count"]),
                seed=int(sampling["seed"]),
                strategy=str(sampling.get("strategy", "random")),
            )
        limit = task_config.get("limit")
        if limit is not None:
            selected = self.apply_limit(selected, int(limit))
        return selected

    def sample_tasks(
        self,
        tasks: list[Any],
        *,
        count: int,
        seed: int,
        strategy: str = "random",
    ) -> list[Any]:
        """Default deterministic prefix/seeded sampling when sampling.enabled=True."""
        import random

        if count >= len(tasks):
            return list(tasks)
        if strategy == "random":
            rng = random.Random(seed)
            indices = sorted(rng.sample(range(len(tasks)), count))
            return [tasks[idx] for idx in indices]
        return list(tasks[:count])

    def apply_limit(self, tasks: list[Any], limit: int) -> list[Any]:
        return tasks[:limit]

    # ------------------------------------------------------------------
    # Work planning & evaluation
    # ------------------------------------------------------------------
    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        """Return ordered ``(task_id, mode)`` work keys for checkpointing."""
        return tuple((extract_task_id(task), "single") for task in tasks)

    def system_prompt_for(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> str | None:
        """Resolve the system prompt for a specific run."""
        return self.system_prompt

    @abstractmethod
    def evaluate(
        self,
        tasks: list[Any],
        agent: Agent,
        evaluation_config: Mapping[str, Any],
        *,
        skip_keys: set[WorkKey] | None = None,
        on_work_item_start: WorkItemStartCallback | None = None,
        on_result: ResultCallback | None = None,
    ) -> list[Any]:
        """Execute evaluation on ``tasks`` using ``agent``."""

    # ------------------------------------------------------------------
    # Serialization, checkpointing & summarization
    # ------------------------------------------------------------------
    def result_key(self, result: Any) -> WorkKey:
        """Return the ``(task_id, mode)`` identity for a single result object."""
        if isinstance(result, Mapping):
            task_id = str(result.get("task_id") or result.get("id") or "")
            mode = str(
                result.get("input_mode")
                or result.get("memory_mode")
                or result.get("history_mode")
                or result.get("observation_mode")
                or "single"
            )
            return (task_id, mode)
        task_id = str(getattr(result, "task_id", None) or getattr(result, "id", ""))
        mode = str(
            getattr(result, "input_mode", None)
            or getattr(result, "memory_mode", None)
            or getattr(result, "history_mode", None)
            or getattr(result, "observation_mode", None)
            or "single"
        )
        return (task_id, mode)

    def serialize_result(self, result: Any) -> dict[str, Any]:
        if is_dataclass(result) and not isinstance(result, type):
            return asdict(result)
        if isinstance(result, Mapping):
            return dict(result)
        raise TypeError(f"Unsupported result type for serialization: {type(result)!r}")

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        """Rehydrate a persisted JSONL record for resume validation."""
        return dict(raw)

    @abstractmethod
    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        """Compute run-level summary dictionary from completed results."""

    def format_summary_text(
        self,
        summary: Mapping[str, Any],
        *,
        error: str | None = None,
    ) -> str:
        """Render human-readable ``summary.txt`` text."""
        total = summary.get("total", 0)
        success = summary.get("success")
        success_rate = summary.get("success_rate")
        parts = [f"family={self.family}", f"total={total}"]
        if success is not None:
            parts.append(f"success={success}")
        if isinstance(success_rate, (int, float)):
            parts.append(f"success_rate={success_rate:.3f}")
        lines = [" ".join(parts)]
        metrics = summary.get("metrics")
        if isinstance(metrics, Mapping):
            metrics_line = summary_metrics_line(dict(metrics))
            if metrics_line:
                lines.append(metrics_line.rstrip("\n"))
        if error is not None:
            lines.append(f"status=interrupted error={error}")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # Optional reproducibility & lifecycle hooks
    # ------------------------------------------------------------------
    def prepare_run_dir(
        self,
        run_dir: Path,
        *,
        tasks: Sequence[Any],
        config: Mapping[str, Any],
        data_path: Path,
    ) -> None:
        """Optional hook executed right after the run directory is initialized."""

    def build_manifest_extras(
        self,
        *,
        tasks: Sequence[Any],
        work_plan: Sequence[WorkKey],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return ``(manifest_fields, fingerprint_extra_fields)`` for manifest.json."""
        return {}, {}

    def code_fingerprint_paths(self) -> list[Path]:
        """Extra source paths (e.g. dataset modules) included in code_sha256."""
        return []
