"""Declarative BenchmarkTask adapter for One-Stroke Euler graph puzzles."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from minibench.core.agent import Agent
from minibench.core.checkpoint import sha256_file
from minibench.core.metrics import summary_metrics_line
from minibench.core.task import (
    BenchmarkTask,
    ResultCallback,
    WorkItemStartCallback,
    WorkKey,
)
from minibench.tasks import register_task


def _normalize_one_stroke_modes(
    evaluation_config: Mapping[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from minibench.datasets.one_stroke.prompting import ONE_STROKE_INPUT_MODES

    removed_fields = sorted({"rule_mode", "rule_modes"} & set(evaluation_config.keys()))
    if removed_fields:
        fields = ", ".join(f"evaluation.{field}" for field in removed_fields)
        raise ValueError(
            f"one-stroke rule evaluation was removed; unsupported: {fields}"
        )

    def normalize(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
        configured = evaluation_config.get(name, default)
        if isinstance(configured, str):
            configured = tuple(
                part.strip() for part in configured.split(",") if part.strip()
            )
        if not isinstance(configured, (list, tuple)):
            raise ValueError(
                f"evaluation.{name} must be a list or comma-separated string"
            )
        return tuple(str(item) for item in configured)

    input_modes = normalize("input_modes", ("image",))
    if not input_modes or set(input_modes) - set(ONE_STROKE_INPUT_MODES):
        raise ValueError(
            "one-stroke input_modes must contain only text or image; "
            f"received {input_modes!r}"
        )
    memory_modes = normalize("memory_modes", ("incremental_state", "step_history_only"))
    return memory_modes, input_modes


@register_task
class OneStrokeTaskAdapter(BenchmarkTask):
    family = "one_stroke"
    game = "one_stroke"
    default_data_path = Path("data/one_stroke/direct.jsonl")
    description = "One-stroke Euler trail/circuit graph puzzles across direct, history, and visual tracks."

    # Declarative capabilities
    direct = True
    rules = False
    history = True
    multimodal = True
    resumable = True

    def __init__(self) -> None:
        from minibench.datasets.one_stroke.prompting import ONE_STROKE_SYSTEM_PROMPT

        self.system_prompt = ONE_STROKE_SYSTEM_PROMPT
        super().__init__()

    def requires_vision(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        _, input_modes = _normalize_one_stroke_modes(evaluation_config)
        return "image" in input_modes and any(
            getattr(task, "capability", "direct") == "multimodal" for task in tasks
        )

    def requires_message_history(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return any(
            getattr(task, "capability", "direct") == "history_memory" for task in tasks
        )

    def validate_evaluation_config(
        self,
        evaluation_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        cfg = super().validate_evaluation_config(evaluation_config)
        memory_modes, input_modes = _normalize_one_stroke_modes(cfg)
        if "memory_modes" in cfg:
            cfg["memory_modes"] = list(memory_modes)
        if "input_modes" in cfg:
            cfg["input_modes"] = list(input_modes)
        return cfg

    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        from minibench.datasets.one_stroke.dataset import load_one_stroke_tasks

        return load_one_stroke_tasks(path or self.default_data_path)

    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        from minibench.datasets.one_stroke.evaluation import plan_one_stroke_work_items

        memory_modes, input_modes = _normalize_one_stroke_modes(evaluation_config)
        plan = tuple(
            plan_one_stroke_work_items(
                tasks,
                memory_modes=memory_modes,
                input_modes=input_modes,
            )
        )
        for key in plan:
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(v, str) and v for v in key)
            ):
                raise ValueError(
                    "one-stroke work planner must return (task_id, mode_key) pairs"
                )
        return plan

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
        from minibench.datasets.one_stroke.evaluation import evaluate_one_stroke_tasks

        memory_modes, input_modes = _normalize_one_stroke_modes(evaluation_config)
        final_max_tokens = evaluation_config.get("final_max_tokens")
        return evaluate_one_stroke_tasks(
            tasks,
            agent,
            prompt_variant=str(evaluation_config.get("prompt_variant", "baseline")),
            memory_modes=memory_modes,
            input_modes=input_modes,
            state_max_tokens=int(evaluation_config.get("state_max_tokens", 512)),
            ack_max_tokens=int(evaluation_config.get("ack_max_tokens", 32)),
            final_max_tokens=(
                int(final_max_tokens) if final_max_tokens is not None else None
            ),
            show_progress=bool(evaluation_config.get("show_progress", False)),
            skip_keys=set(skip_keys) if skip_keys else None,
            on_work_item_start=on_work_item_start,
            on_result=on_result,
        )

    def result_key(self, result: Any) -> WorkKey:
        from minibench.datasets.one_stroke.evaluation import one_stroke_result_key

        return one_stroke_result_key(result)

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.one_stroke.evaluation import OneStrokeInstanceResult

        payload = dict(raw)
        for field_name in (
            "conversation",
            "tags",
            "history_protocol_reasons",
            "history_step_audits",
        ):
            value = payload.get(field_name)
            if isinstance(value, list):
                payload[field_name] = tuple(value)
        return OneStrokeInstanceResult(**payload)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.one_stroke.evaluation import summarize_one_stroke

        summary = summarize_one_stroke(results)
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
            f"success_rate={summary['success_rate']:.3f}\n"
        )
        metrics = summary.get("metrics")
        if isinstance(metrics, Mapping):
            text += summary_metrics_line(dict(metrics))
        if error is not None:
            text += f"status=interrupted error={error}\n"
        return text

    def build_manifest_extras(
        self,
        *,
        tasks: Sequence[Any],
        work_plan: Sequence[WorkKey],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from minibench.datasets.one_stroke.dataset import (
            has_one_stroke_solution,
            one_stroke_edge_ids,
            simulate_one_stroke_history,
        )

        _, input_modes = _normalize_one_stroke_modes(evaluation_config)
        assets: list[dict[str, str]] = []
        for task in tasks:
            if task.capability != "multimodal":
                continue
            if task.image_path is None:
                raise ValueError(f"{task.id}: multimodal tasks require an image")
            path = Path(task.image_path).resolve()
            assets.append(
                {"task_id": task.id, "path": str(path), "sha256": sha256_file(path)}
            )
        assets.sort(key=lambda asset: asset["task_id"])

        def counts(field: str) -> dict[str, int]:
            result: dict[str, int] = {}
            for task in tasks:
                key = str(getattr(task, field))
                result[key] = result.get(key, 0) + 1
            return dict(sorted(result.items()))

        history_tasks = [t for t in tasks if t.capability == "history_memory"]
        multimodal_tasks = [t for t in tasks if t.capability == "multimodal"]
        tasks_by_id = {t.id: t for t in tasks}
        protocol_generation_total = sum(
            len(tasks_by_id[task_id].history_events) + 1
            if mode.startswith("memory:")
            else 1
            for task_id, mode in work_plan
        )
        base_solution_flags = [
            has_one_stroke_solution(
                t.vertices, t.edges, start=t.start, end=t.end
            )
            for t in tasks
        ]
        history_completion_flags: list[bool] = []
        for task in history_tasks:
            state = simulate_one_stroke_history(task)
            remaining_ids = set(state.remaining_edge_ids)
            remaining_edges = tuple(
                edge
                for edge_id, edge in zip(one_stroke_edge_ids(task.edges), task.edges)
                if edge_id in remaining_ids
            )
            history_completion_flags.append(
                has_one_stroke_solution(
                    task.vertices,
                    remaining_edges,
                    start=state.current_vertex,
                    end=task.end,
                )
            )
        negative_history_count = sum(int(not v) for v in history_completion_flags)
        visual_gap_not_estimable = bool(multimodal_tasks) and not {
            "text",
            "image",
        }.issubset(input_modes)
        profile = {
            "task_total": len(tasks),
            "work_item_total": len(work_plan),
            "protocol_generation_total": protocol_generation_total,
            "by_capability": counts("capability"),
            "by_difficulty": counts("difficulty"),
            "by_solution_exists": {
                "true": sum(int(v) for v in base_solution_flags),
                "false": sum(int(not v) for v in base_solution_flags),
            },
            "history": {
                "task_total": len(history_tasks),
                "negative_history_count": negative_history_count,
                "no_negative_history_cases": (
                    negative_history_count == 0 if history_tasks else None
                ),
            },
            "multimodal": {
                "task_total": len(multimodal_tasks),
                "selected_input_modes": list(input_modes),
                "visual_gap_not_estimable": visual_gap_not_estimable,
            },
        }
        warnings: list[dict[str, Any]] = [
            {
                "code": "cross_track_raw_scores_not_attributable",
                "category": "interpretation",
                "applies_to": ["direct", "history", "multimodal"],
                "message": (
                    "Do not attribute raw score differences across direct, history, "
                    "and multimodal tracks to capability alone when model identity "
                    "or dataset fingerprint differs."
                ),
            }
        ]
        if history_tasks:
            warnings.append(
                {
                    "code": "history_transcript_context_not_persistent_memory",
                    "category": "design",
                    "applies_to": ["history"],
                    "message": (
                        "History tasks measure state tracking inside the supplied "
                        "conversation transcript, not persistent memory across sessions."
                    ),
                }
            )
            if negative_history_count == 0:
                warnings.append(
                    {
                        "code": "history_no_negative_history_cases",
                        "category": "design",
                        "applies_to": ["history"],
                        "message": (
                            "All loaded history tasks are structurally completable; "
                            "there are no negative history cases."
                        ),
                    }
                )
        if multimodal_tasks:
            warnings.append(
                {
                    "code": "multimodal_report_path_transcription_and_joint",
                    "category": "interpretation",
                    "applies_to": ["multimodal"],
                    "required_score_views": [
                        "multimodal_path_score",
                        "multimodal_transcription_score",
                        "multimodal_joint_score",
                    ],
                    "message": (
                        "Interpret multimodal tasks using separate path, "
                        "graph-transcription, and joint scores."
                    ),
                }
            )
        if visual_gap_not_estimable:
            warnings.append(
                {
                    "code": "multimodal_visual_gap_not_estimable",
                    "category": "design",
                    "applies_to": ["multimodal"],
                    "selected_input_modes": list(input_modes),
                    "message": (
                        "A paired text/image visual gap requires both text "
                        "and image results from this run."
                    ),
                }
            )
        manifest_extras = {
            "input_assets": assets,
            "dataset_profile": profile,
            "interpretation_warnings": warnings,
        }
        fingerprint_extras = {
            "input_asset_hashes": [
                {"task_id": asset["task_id"], "sha256": asset["sha256"]}
                for asset in assets
            ],
            "dataset_profile": profile,
        }
        return manifest_extras, fingerprint_extras

    def code_fingerprint_paths(self) -> list[Path]:
        root = Path(__file__).resolve().parents[1] / "datasets" / "one_stroke"
        return sorted(root.glob("*.py"))
