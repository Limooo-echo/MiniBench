"""Declarative BenchmarkTask adapter for Zebra logic-grid puzzles."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from minibench.core.agent import Agent
from minibench.core.metrics import summary_metrics_line
from minibench.core.task import (
    BenchmarkTask,
    ResultCallback,
    WorkItemStartCallback,
    WorkKey,
)
from minibench.tasks import register_task


@register_task
class ZebraTaskAdapter(BenchmarkTask):
    family = "zebra"
    game = "zebra"
    default_data_path = Path("data/zebra/eval.jsonl")
    description = "Zebra logic-grid deduction across direct, rule, and history tracks."

    # Declarative capabilities
    direct = True
    rules = True
    history = True
    multimodal = False
    resumable = True

    def __init__(self) -> None:
        from minibench.datasets.zebra.prompting import ZEBRA_SYSTEM_PROMPT

        self.system_prompt = ZEBRA_SYSTEM_PROMPT
        super().__init__()

    def requires_vision(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return False

    def requires_message_history(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return any(getattr(task, "capability", "direct") == "history_memory" for task in tasks)

    def validate_evaluation_config(
        self,
        evaluation_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        from minibench.datasets.zebra.evaluation import MEMORY_MODES

        cfg = super().validate_evaluation_config(evaluation_config)
        if "memory_modes" in cfg:
            memory_modes = cfg["memory_modes"]
            if isinstance(memory_modes, str):
                memory_modes = [
                    part.strip() for part in memory_modes.split(",") if part.strip()
                ]
            if not isinstance(memory_modes, (list, tuple)) or not memory_modes:
                raise ValueError("zebra: evaluation.memory_modes must be a non-empty list")
            normalized_modes = tuple(str(mode) for mode in memory_modes)
            unsupported = set(normalized_modes) - set(MEMORY_MODES)
            if unsupported:
                raise ValueError(
                    f"zebra: unsupported evaluation.memory_modes: {sorted(unsupported)}"
                )
            cfg["memory_modes"] = list(normalized_modes)
        for field_name in (
            "state_max_tokens",
            "ack_max_tokens",
            "final_max_tokens",
            "state_validation_timeout_ms",
        ):
            value = cfg.get(field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"zebra: evaluation.{field_name} must be a positive integer")
        return cfg

    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        from minibench.datasets.zebra.dataset import load_zebra_tasks

        return load_zebra_tasks(path or self.default_data_path)

    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        from minibench.datasets.zebra.evaluation import (
            MEMORY_MODES,
            SINGLE_WORK_MODE,
            plan_zebra_work_items,
        )

        selected_modes = tuple(evaluation_config.get("memory_modes", MEMORY_MODES))
        plan = plan_zebra_work_items(tasks, selected_modes)
        return tuple(
            (task.id, mode if mode is not None else SINGLE_WORK_MODE)
            for task, mode in plan
        )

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
        from minibench.datasets.zebra.evaluation import (
            MEMORY_MODES,
            evaluate_zebra_tasks,
        )

        memory_modes = evaluation_config.get("memory_modes", MEMORY_MODES)
        if isinstance(memory_modes, str):
            memory_modes = (memory_modes,)
        final_max_tokens = evaluation_config.get("final_max_tokens")
        return evaluate_zebra_tasks(
            tasks,
            agent,
            memory_modes=tuple(memory_modes),
            state_max_tokens=int(evaluation_config.get("state_max_tokens", 2048)),
            ack_max_tokens=int(evaluation_config.get("ack_max_tokens", 32)),
            final_max_tokens=(
                int(final_max_tokens) if final_max_tokens is not None else None
            ),
            state_validation_timeout_ms=int(
                evaluation_config.get("state_validation_timeout_ms", 10000)
            ),
            show_progress=bool(evaluation_config.get("show_progress", False)),
            skip_keys=skip_keys or (),
            on_work_item_start=on_work_item_start,
            on_result=on_result,
        )

    def result_key(self, result: Any) -> WorkKey:
        from minibench.datasets.zebra.evaluation import zebra_result_key

        return zebra_result_key(result)

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.zebra.evaluation import (
            MEMORY_MODES,
            SINGLE_WORK_MODE,
            plan_zebra_work_items,
            score_zebra_output,
            zebra_result_from_dict,
            zebra_result_key,
        )

        result = zebra_result_from_dict(raw)
        key = zebra_result_key(result)
        task = tasks_by_id.get(result.task_id)
        if task is None:
            raise ValueError(f"unknown task_id {result.task_id!r}")
        selected_modes = tuple(evaluation_config.get("memory_modes", MEMORY_MODES))
        expected_modes = {
            (t.id, m if m is not None else SINGLE_WORK_MODE): m
            for t, m in plan_zebra_work_items(list(tasks_by_id.values()), selected_modes)
        }
        if key not in expected_modes:
            raise ValueError(f"unexpected work item {key[0]}/{key[1]}")
        expected_mode = expected_modes[key]
        expected_metadata = {
            "source_id": task.source_id,
            "variant": task.variant,
            "size": task.size,
            "difficulty": task.difficulty,
            "capability": task.capability,
            "rule_mode": task.rule_mode,
            "memory_mode": expected_mode,
            "tags": task.tags,
        }
        for field_name, expected_value in expected_metadata.items():
            if getattr(result, field_name) != expected_value:
                raise ValueError(
                    f"mismatched {field_name} for {key[0]}/{key[1]}"
                )
        rescored = score_zebra_output(task, result.raw_output)
        for field_name in (
            "success",
            "score",
            "correct_cells",
            "total_cells",
            "cell_accuracy",
            "parsed",
            "no_answer",
            "reasoning",
        ):
            if getattr(result, field_name) != rescored[field_name]:
                raise ValueError(
                    f"inconsistent {field_name} for {key[0]}/{key[1]}"
                )
        for field_name in ("is_legal", "legality_reasons"):
            if field_name in raw and getattr(result, field_name) != rescored[field_name]:
                raise ValueError(
                    f"inconsistent {field_name} for {key[0]}/{key[1]}"
                )
        result = replace(
            result,
            is_legal=rescored["is_legal"],
            legality_reasons=rescored["legality_reasons"],
        )
        if expected_mode is None and result.conversation:
            raise ValueError(f"unexpected conversation for direct item {key[0]}/{key[1]}")
        return result

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.zebra.evaluation import summarize_zebra

        summary = summarize_zebra(results)
        if planned_total is not None:
            summary["planned_total"] = planned_total
            summary["completed_total"] = len(results)
            summary["remaining_total"] = max(planned_total - len(results), 0)
            summary["run_status"] = run_status
            if error is not None:
                summary["error"] = error
        return summary

    def format_summary_text(
        self,
        summary: Mapping[str, Any],
        *,
        error: str | None = None,
    ) -> str:
        text = (
            f"total={summary['total']} success={summary['success']} "
            f"puzzle_accuracy={summary['puzzle_accuracy']:.3f} "
            f"cell_accuracy={summary['cell_accuracy']:.3f}\n"
        )
        metrics = summary.get("metrics")
        if isinstance(metrics, Mapping):
            text += summary_metrics_line(dict(metrics))
        if error is not None:
            text += f"status=interrupted error={error}\n"
        return text

    def code_fingerprint_paths(self) -> list[Path]:
        root = Path(__file__).resolve().parents[1] / "datasets" / "zebra"
        return sorted(root.glob("*.py"))
