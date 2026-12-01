"""Declarative BenchmarkTask adapters for Riichi Mahjong tracks."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from minibench.core.agent import Agent
from minibench.core.metrics import summary_metrics_line
from minibench.core.task import (
    BenchmarkTask,
    ResultCallback,
    WorkItemStartCallback,
    WorkKey,
    extract_task_id,
)
from minibench.tasks import register_task


def _select_mahjong_rule_configuration(
    tasks: list[Any],
    evaluation_config: Mapping[str, Any],
) -> list[Any]:
    from minibench.datasets.mahjong_rule_variants.rules import (
        active_rules_for_channel,
        channel_for_rules,
    )

    channel = evaluation_config.get("rule_channel")
    configured_channels = evaluation_config.get("rule_channels")
    configured_rules = evaluation_config.get("rules")
    configured_selectors = sum(
        value is not None for value in (channel, configured_channels, configured_rules)
    )
    if configured_selectors > 1:
        raise ValueError(
            "configure only one of evaluation.rule_channel, "
            "evaluation.rule_channels, or evaluation.rules"
        )
    if configured_channels is not None:
        if isinstance(configured_channels, str):
            configured_channels = [
                c.strip() for c in configured_channels.split(",") if c.strip()
            ]
        if not isinstance(configured_channels, (list, tuple)) or not all(
            isinstance(item, str) for item in configured_channels
        ):
            raise ValueError("evaluation.rule_channels must be a list of strings")
        if not configured_channels:
            raise ValueError("evaluation.rule_channels must not be empty")
        if len(configured_channels) != len(set(configured_channels)):
            raise ValueError("evaluation.rule_channels must not contain duplicates")
        for selected_channel in configured_channels:
            active_rules_for_channel(selected_channel)
        wanted_channels = set(configured_channels)
        selected = [task for task in tasks if task.channel in wanted_channels]
        if not selected:
            raise ValueError("Mahjong rule configuration selected no tasks")
        return selected
    if configured_rules is not None:
        if isinstance(configured_rules, str):
            configured_rules = [
                r.strip() for r in configured_rules.split(",") if r.strip()
            ]
        if not isinstance(configured_rules, (list, tuple)):
            raise ValueError("evaluation.rules must be a list or comma-separated string")
        channel = channel_for_rules(tuple(str(rule) for rule in configured_rules))
    if channel is None:
        return tasks
    channel = str(channel)
    active_rules_for_channel(channel)
    selected = [task for task in tasks if task.channel == channel]
    if not selected:
        raise ValueError(f"Mahjong rule configuration selected no tasks: {channel}")
    return selected


def _normalize_mahjong_input_modes(
    evaluation_config: Mapping[str, Any],
) -> tuple[str, ...] | None:
    modes = evaluation_config.get("input_modes")
    if modes is None:
        return None
    if isinstance(modes, str):
        modes = tuple(m.strip() for m in modes.split(",") if m.strip())
    if not isinstance(modes, (list, tuple)) or not modes:
        raise ValueError("mahjong: evaluation.input_modes must be a non-empty list")
    normalized = tuple(str(m) for m in modes)
    unsupported = set(normalized) - {"text", "image"}
    if unsupported:
        raise ValueError(
            f"mahjong: unsupported evaluation.input_modes: {sorted(unsupported)}"
        )
    return normalized


@register_task
class MahjongStaticTask(BenchmarkTask):
    family = "mahjong"
    game = "mahjong"
    default_data_path = Path("data/mahjong/tasks.jsonl")
    description = "Riichi Mahjong static tile-shape reasoning (text direct and visual tracks)."

    direct = True
    rules = False
    history = False
    multimodal = True
    resumable = True

    def __init__(self) -> None:
        from minibench.datasets.mahjong.prompting import MAHJONG_SYSTEM_PROMPT

        self.system_prompt = MAHJONG_SYSTEM_PROMPT
        super().__init__()

    def validate_evaluation_config(
        self,
        evaluation_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        cfg = super().validate_evaluation_config(evaluation_config)
        modes = _normalize_mahjong_input_modes(cfg)
        if modes is not None:
            cfg["input_modes"] = list(modes)
        return cfg

    def _task_modes(
        self,
        task: Any,
        evaluation_config: Mapping[str, Any],
    ) -> tuple[str, ...]:
        modes = _normalize_mahjong_input_modes(evaluation_config)
        is_visual = "visual" in getattr(task, "tags", ()) or getattr(task, "image", None) is not None
        if not is_visual:
            return ("text",)
        if modes is None:
            return ("image",)
        return modes

    def requires_vision(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return any(
            "image" in self._task_modes(task, evaluation_config) for task in tasks
        )

    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        from minibench.datasets.mahjong.dataset import load_mahjong_tasks

        return load_mahjong_tasks(path or self.default_data_path)

    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        return tuple(
            (extract_task_id(task), mode)
            for task in tasks
            for mode in self._task_modes(task, evaluation_config)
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
        from minibench.datasets.mahjong.evaluation import evaluate_mahjong_tasks

        input_modes = _normalize_mahjong_input_modes(evaluation_config)
        show_progress = bool(evaluation_config.get("show_progress", False))
        if not skip_keys:
            return evaluate_mahjong_tasks(
                tasks,
                agent,
                input_modes=input_modes,
                show_progress=show_progress,
                on_result=on_result,
            )
        collected: list[Any] = []
        for task in tasks:
            tid = extract_task_id(task)
            pending_modes = tuple(
                m for m in self._task_modes(task, evaluation_config) if (tid, m) not in skip_keys
            )
            if not pending_modes:
                continue
            collected.extend(
                evaluate_mahjong_tasks(
                    [task],
                    agent,
                    input_modes=pending_modes,
                    show_progress=show_progress,
                    on_result=on_result,
                )
            )
        return collected

    def result_key(self, result: Any) -> WorkKey:
        if isinstance(result, Mapping):
            return (str(result["task_id"]), str(result.get("input_mode", "text")))
        return (str(result.task_id), str(result.input_mode))

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.mahjong.evaluation import MahjongInstanceResult

        payload = dict(raw)
        if isinstance(payload.get("tags"), list):
            payload["tags"] = tuple(payload["tags"])
        return MahjongInstanceResult(**payload)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.mahjong.evaluation import summarize_mahjong

        return summarize_mahjong(
            results,
            planned_total=planned_total,
            run_status=run_status,
            error=error,
        )

    def format_summary_text(
        self,
        summary: Mapping[str, Any],
        *,
        error: str | None = None,
    ) -> str:
        text = (
            f"total={summary['total']} success={summary['success']} "
            f"success_rate={summary['success_rate']:.3f}\n"
        )
        metrics = summary.get("metrics")
        if isinstance(metrics, Mapping):
            text += summary_metrics_line(dict(metrics))
        if error is not None:
            text += f"status=interrupted error={error}\n"
        return text

    def code_fingerprint_paths(self) -> list[Path]:
        root = Path(__file__).resolve().parents[1] / "datasets" / "mahjong"
        return sorted(root.glob("*.py"))


@register_task
class MahjongSoloTask(BenchmarkTask):
    family = "mahjong_solo"
    game = "mahjong"
    default_data_path = Path("data/mahjong_solo/tasks_win.jsonl")
    description = "Single-player Riichi Mahjong draw-discard trajectories (full-hand & history-only)."

    direct = True
    rules = False
    history = True
    multimodal = False
    resumable = True

    def __init__(self) -> None:
        from minibench.datasets.mahjong_solo.prompting import MAHJONG_SOLO_SYSTEM_PROMPT

        self.system_prompt = MAHJONG_SOLO_SYSTEM_PROMPT
        super().__init__()

    def validate_evaluation_config(
        self,
        evaluation_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        cfg = super().validate_evaluation_config(evaluation_config)
        mode = str(cfg.get("observation_mode", "full-hand"))
        if mode not in {"full-hand", "history-only"}:
            raise ValueError(
                "mahjong_solo: evaluation.observation_mode must be full-hand or history-only"
            )
        cfg["observation_mode"] = mode
        return cfg

    def requires_message_history(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return str(evaluation_config.get("observation_mode", "full-hand")) == "history-only"

    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        from minibench.datasets.mahjong_solo.dataset import load_mahjong_solo_tasks

        return load_mahjong_solo_tasks(path or self.default_data_path)

    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        mode = str(evaluation_config.get("observation_mode", "full-hand"))
        return tuple((extract_task_id(t), mode) for t in tasks)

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
        from minibench.datasets.mahjong_solo.evaluation import evaluate_mahjong_solo_tasks

        mode = str(evaluation_config.get("observation_mode", "full-hand"))
        remaining = [
            t for t in tasks if not skip_keys or (extract_task_id(t), mode) not in skip_keys
        ]
        if not remaining:
            return []

        def emit_single(completed_list: list[Any]) -> None:
            if on_result is not None and completed_list:
                on_result(completed_list[-1])

        return evaluate_mahjong_solo_tasks(
            remaining,
            agent,
            observation_mode=mode,
            show_progress=bool(evaluation_config.get("show_progress", False)),
            on_result=emit_single if on_result is not None else None,
        )

    def result_key(self, result: Any) -> WorkKey:
        if isinstance(result, Mapping):
            return (str(result["task_id"]), str(result["observation_mode"]))
        return (str(result.task_id), str(result.observation_mode))

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.mahjong_solo.evaluation import MahjongSoloInstanceResult

        payload = dict(raw)
        for field_name in (
            "raw_outputs",
            "first_attempt_outputs",
            "shanten_optimal_steps",
            "reasoning_traces",
            "conversation",
            "agent_actions",
            "final_hand",
            "reasons",
            "tags",
            "step_scores",
        ):
            if isinstance(payload.get(field_name), list):
                payload[field_name] = tuple(payload[field_name])
        return MahjongSoloInstanceResult(**payload)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.mahjong_solo.evaluation import summarize_mahjong_solo

        return summarize_mahjong_solo(
            results,
            planned_total=planned_total,
            run_status=run_status,
            error=error,
        )

    def code_fingerprint_paths(self) -> list[Path]:
        root = Path(__file__).resolve().parents[1] / "datasets" / "mahjong_solo"
        return sorted(root.glob("*.py"))


@register_task
class MahjongRuleVariantsTask(BenchmarkTask):
    family = "mahjong_rule_variants"
    game = "mahjong"
    default_data_path = Path("data/mahjong_solo/tasks_win.jsonl")
    description = "Riichi Mahjong rule-adaptation channels (wildcard & cyclic substitution)."

    direct = False
    rules = True
    history = True
    multimodal = False
    resumable = True

    def __init__(self) -> None:
        from minibench.datasets.mahjong_rule_variants.prompting import (
            MAHJONG_RULE_VARIANT_SYSTEM_PROMPT,
        )

        self.system_prompt = MAHJONG_RULE_VARIANT_SYSTEM_PROMPT
        super().__init__()

    def run_name_prefix(self) -> str:
        return "mahjong-rules"

    def validate_evaluation_config(
        self,
        evaluation_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        cfg = super().validate_evaluation_config(evaluation_config)
        mode = str(cfg.get("observation_mode", "full-hand"))
        if mode not in {"full-hand", "history-only"}:
            raise ValueError(
                "mahjong_rule_variants: evaluation.observation_mode must be "
                "full-hand or history-only"
            )
        cfg["observation_mode"] = mode
        return cfg

    def requires_message_history(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return str(evaluation_config.get("observation_mode", "full-hand")) == "history-only"

    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        from minibench.datasets.mahjong_rule_variants.dataset import (
            load_mahjong_rule_variant_tasks,
        )

        return load_mahjong_rule_variant_tasks(path or self.default_data_path)

    def select_tasks(
        self,
        tasks: list[Any],
        task_config: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
        data_path: Path,
    ) -> list[Any]:
        # First apply rule channel filtering, then ID/limit selection by source task.
        filtered = _select_mahjong_rule_configuration(tasks, evaluation_config)
        task_ids = task_config.get("task_ids") or []
        if task_ids:
            wanted = set(task_ids)
            filtered = [
                t
                for t in filtered
                if t.id in wanted or t.source_task_id in wanted
            ]
            found = {
                req
                for req in wanted
                if any(t.id == req or t.source_task_id == req for t in filtered)
            }
            missing = wanted - found
            if missing:
                raise ValueError(f"unknown task id(s): {', '.join(sorted(missing))}")
            # Avoid duplicate ID filtering in super().select_tasks
            stripped = dict(task_config)
            stripped["task_ids"] = []
            return super().select_tasks(filtered, stripped, evaluation_config, data_path)
        return super().select_tasks(filtered, task_config, evaluation_config, data_path)

    def apply_limit(self, tasks: list[Any], limit: int) -> list[Any]:
        # Limit by distinct source_task_id so all active channels stay paired.
        source_ids = list(dict.fromkeys(task.source_task_id for task in tasks))
        selected_source_ids = set(source_ids[:limit])
        return [task for task in tasks if task.source_task_id in selected_source_ids]

    def system_prompt_for(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> str | None:
        from minibench.datasets.mahjong_rule_variants.prompting import (
            system_prompt_for_rule_channel,
        )

        channels = {getattr(t, "channel", None) for t in tasks}
        if len(channels) == 1:
            channel = next(iter(channels))
            if isinstance(channel, str):
                return system_prompt_for_rule_channel(channel)
        return self.system_prompt

    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        mode = str(evaluation_config.get("observation_mode", "full-hand"))
        return tuple((extract_task_id(t), mode) for t in tasks)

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
        from minibench.datasets.mahjong_rule_variants.evaluation import (
            evaluate_mahjong_rule_variant_tasks,
        )

        mode = str(evaluation_config.get("observation_mode", "full-hand"))
        remaining = [
            t for t in tasks if not skip_keys or (extract_task_id(t), mode) not in skip_keys
        ]
        if not remaining:
            return []

        def emit_single(completed_list: list[Any]) -> None:
            if on_result is not None and completed_list:
                on_result(completed_list[-1])

        return evaluate_mahjong_rule_variant_tasks(
            remaining,
            agent,
            observation_mode=mode,
            show_progress=bool(evaluation_config.get("show_progress", False)),
            on_result=emit_single if on_result is not None else None,
        )

    def result_key(self, result: Any) -> WorkKey:
        if isinstance(result, Mapping):
            return (str(result["task_id"]), str(result["observation_mode"]))
        return (str(result.task_id), str(result.observation_mode))

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.mahjong_rule_variants.evaluation import (
            MahjongRuleVariantInstanceResult,
        )

        payload = dict(raw)
        for field_name in (
            "active_rules",
            "raw_outputs",
            "first_attempt_outputs",
            "shanten_optimal_steps",
            "reasoning_traces",
            "conversation",
            "agent_actions",
            "final_hand",
            "reasons",
            "tags",
            "step_scores",
        ):
            if isinstance(payload.get(field_name), list):
                payload[field_name] = tuple(payload[field_name])
        return MahjongRuleVariantInstanceResult(**payload)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.mahjong_rule_variants.evaluation import (
            summarize_mahjong_rule_variants,
        )

        return summarize_mahjong_rule_variants(
            results,
            planned_total=planned_total,
            run_status=run_status,
            error=error,
        )

    def code_fingerprint_paths(self) -> list[Path]:
        root = Path(__file__).resolve().parents[1] / "datasets" / "mahjong_rule_variants"
        return sorted(root.glob("*.py"))
