"""Unified, capability-driven experiment runner with zero task-name branching."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from minibench.core.checkpoint import (
    CheckpointRun,
    build_run_manifest,
    validate_run_name,
)
from minibench.factory.agents import make_agent_from_config
from minibench.factory.providers import provider_supports_vision
from minibench.tasks import get_task


def _verify_capabilities(
    *,
    task_adapter: Any,
    tasks: list[Any],
    evaluation_config: dict[str, Any],
    agent_config: dict[str, Any],
    provider_config: dict[str, Any],
) -> None:
    """Fail fast before any paid API call when declared capabilities disagree."""
    uses_predictions = bool(agent_config.get("predictions"))
    if not uses_predictions and task_adapter.requires_vision(tasks, evaluation_config):
        if not provider_supports_vision(provider_config):
            provider_name = provider_config.get("name", "generic")
            model_name = provider_config.get("model") or "<default>"
            raise ValueError(
                f"Task {task_adapter.family!r} requires vision input for the selected "
                f"evaluation modes, but provider={provider_name!r} (model={model_name!r}) "
                "does not support image attachments (supports_vision=false). "
                "Use a vision-capable provider (e.g. --provider qwen) or select text-only modes."
            )


def run_family_experiment(config: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Run any registered BenchmarkTask through the single unified lifecycle."""
    task_config = config["task"]
    family = str(task_config["family"])
    task_adapter = get_task(family)

    data_path = Path(task_config.get("path") or task_adapter.default_data_path)
    evaluation_config = task_adapter.validate_evaluation_config(
        dict(config.get("evaluation") or {})
    )

    loaded_tasks = task_adapter.load_tasks(data_path)
    tasks = task_adapter.select_tasks(
        loaded_tasks,
        task_config,
        evaluation_config,
        data_path,
    )
    if not tasks:
        raise ValueError(f"{task_adapter.family}: task selection yielded zero tasks")

    _verify_capabilities(
        task_adapter=task_adapter,
        tasks=tasks,
        evaluation_config=evaluation_config,
        agent_config=config["agent"],
        provider_config=config.get("provider") or {},
    )

    work_plan = task_adapter.plan_work_items(tasks, evaluation_config)
    run_config = config["run"]
    on_existing = str(run_config.get("on_existing", "error"))
    run_name = validate_run_name(
        run_config.get("run_name"),
        on_existing=on_existing,
        default_prefix=task_adapter.run_name_prefix(),
    )

    manifest = build_run_manifest(
        task_adapter=task_adapter,
        config=config,
        data_path=data_path,
        tasks=tasks,
        work_plan=work_plan,
        evaluation_config=evaluation_config,
    )

    with CheckpointRun(
        task_adapter=task_adapter,
        output_dir=run_config.get("output_dir", "runs"),
        run_name=run_name,
        on_existing=on_existing,
        manifest=manifest,
        config=config,
        data_path=data_path,
        tasks=tasks,
        evaluation_config=evaluation_config,
        work_plan=work_plan,
    ) as checkpoint:
        if checkpoint.completed_keys == set(work_plan):
            return checkpoint.run_dir, checkpoint.mark_completed()

        try:
            system_prompt = task_adapter.system_prompt_for(tasks, evaluation_config)
            agent = make_agent_from_config(
                config["agent"],
                config.get("provider", {}),
                system_prompt=system_prompt,
            )
            if task_adapter.requires_message_history(tasks, evaluation_config):
                if not callable(getattr(agent, "generate_messages", None)) and not callable(
                    getattr(agent, "generate_messages_for_phase", None)
                ):
                    raise ValueError(
                        f"Task {task_adapter.family!r} requires multi-turn message history, "
                        f"but agent {getattr(agent, 'name', type(agent).__name__)!r} "
                        "does not implement generate_messages()."
                    )

            task_adapter.evaluate(
                tasks,
                agent,
                evaluation_config,
                skip_keys=set(checkpoint.completed_keys),
                on_work_item_start=checkpoint.start_work_item,
                on_result=checkpoint.record_result,
            )
            missing = set(work_plan) - checkpoint.completed_keys
            if missing:
                rendered = ", ".join(
                    f"{task_id}/{mode}" for task_id, mode in sorted(missing)
                )
                raise RuntimeError(
                    f"{task_adapter.family} evaluator returned without completing "
                    f"work item(s): {rendered}"
                )
        except (Exception, KeyboardInterrupt) as exc:
            checkpoint.mark_interrupted(exc)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise RuntimeError(
                f"{task_adapter.family} evaluation failed after "
                f"{len(checkpoint.results)}/{checkpoint.planned_total} results; "
                f"partial results saved to {checkpoint.run_dir}. To resume with "
                f"the unchanged semantic config, set run.run_name={checkpoint.run_name!r} "
                f"and run.on_existing='resume': {exc}"
            ) from exc

        return checkpoint.run_dir, checkpoint.mark_completed()
