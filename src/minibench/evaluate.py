"""Public experiment evaluation entrypoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from minibench.experiments.runner import run_family_experiment
from minibench.factory.config import (
    compose_experiment_config,
    load_experiment_config,
    validate_experiment_config,
)


def run_config(path: str | Path, **overrides: Any) -> dict[str, Any]:
    config = load_experiment_config(path, **overrides)
    return run_experiment(config)


def run_task_preset(
    task: str | Path,
    *,
    agent: str | Path | None = None,
    provider: str | Path | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    predictions: str | Path | None = None,
    limit: int | None = None,
    task_ids: Sequence[str] | None = None,
    smoke: bool = False,
    eval_overrides: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    on_existing: str | None = None,
) -> dict[str, Any]:
    config = compose_experiment_config(
        task=task,
        agent=agent,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key_env=api_key_env,
        predictions=predictions,
        limit=limit,
        task_ids=task_ids,
        smoke=smoke,
        eval_overrides=eval_overrides,
        output_dir=output_dir,
        run_name=run_name,
        on_existing=on_existing,
    )
    return run_experiment(config)


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    normalized = validate_experiment_config(config)
    run_dir, summary = run_family_experiment(normalized)
    return {"run_dir": str(run_dir), **summary}
