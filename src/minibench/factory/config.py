"""Layered experiment configuration loading, composition, and validation.

Supports both:
1. Composable layered configs (``config/defaults.yaml`` + ``config/tasks/*.yaml``
   + ``config/agents/*.yaml`` + ``config/providers/*.yaml`` + CLI overrides).
2. Standalone full YAML files (optionally with an ``extends`` list).

Task-specific ``evaluation`` validation is delegated directly to the registered
:class:`BenchmarkTask` adapter with zero task-name branching.
"""
from __future__ import annotations

from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from minibench.core.prompts import DEFAULT_PROMPT_VERSION
from minibench.factory.agents import AGENT_NAMES, SAMPLED_AGENTS
from minibench.tasks import canonical_family_name, get_task, list_task_families

CONFIG_ROOT = Path("config")
DEFAULT_CONFIG_PATH = CONFIG_ROOT / "defaults.yaml"

REQUIRED_SECTIONS = ("task", "agent", "provider", "run")
BASE_AGENT_FIELDS = frozenset({"name", "predictions", "max_tokens"})
RUNTIME_AGENT_FIELDS = BASE_AGENT_FIELDS | {
    "prompt_version",
    "trace",
    "max_llm_calls",
    "max_total_tokens",
    "max_format_repairs",
}
REASONING_AGENT_FIELDS = frozenset(
    {
        "reasoning_temperature",
        "final_temperature",
        "max_reasoning_tokens",
    }
)
SAMPLED_REASONING_AGENT_FIELDS = REASONING_AGENT_FIELDS | {"samples"}
TOT_AGENT_FIELDS = frozenset(
    {
        "max_depth",
        "branching_factor",
        "beam_width",
        "max_search_nodes",
    }
)
AGENT_ALLOWED_FIELDS: dict[str, frozenset[str]] = {
    "passthrough": BASE_AGENT_FIELDS,
    "direct": RUNTIME_AGENT_FIELDS | {"final_temperature"},
    "cot": RUNTIME_AGENT_FIELDS | REASONING_AGENT_FIELDS,
    "self-consistency": RUNTIME_AGENT_FIELDS | SAMPLED_REASONING_AGENT_FIELDS,
    "best-of-n": (
        RUNTIME_AGENT_FIELDS | SAMPLED_REASONING_AGENT_FIELDS | {"selection_seed"}
    ),
    "tot": RUNTIME_AGENT_FIELDS | REASONING_AGENT_FIELDS | TOT_AGENT_FIELDS,
    "plan-then-solve": RUNTIME_AGENT_FIELDS | REASONING_AGENT_FIELDS,
    "critic-refine": RUNTIME_AGENT_FIELDS | REASONING_AGENT_FIELDS,
    "least-to-most": (
        RUNTIME_AGENT_FIELDS | REASONING_AGENT_FIELDS | {"max_subproblems"}
    ),
}

OPTIONAL_POSITIVE_INTEGER_FIELDS = frozenset(
    {
        "max_llm_calls",
        "max_total_tokens",
        "max_search_nodes",
    }
)
POSITIVE_INTEGER_FIELDS = frozenset(
    {
        "max_tokens",
        "max_reasoning_tokens",
        "max_depth",
        "branching_factor",
        "beam_width",
        "max_subproblems",
    }
)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two config mappings without mutating inputs."""
    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return raw


def resolve_layer_path(
    spec: str | Path,
    *,
    layer: str,
    config_root: Path = CONFIG_ROOT,
) -> Path:
    """Resolve a short preset name (e.g. ``zebra_direct``, ``cot``) or YAML path."""
    candidate = Path(spec)
    if candidate.is_file():
        return candidate
    normalized = str(spec).strip()
    candidates = [
        config_root / layer / f"{normalized}.yaml",
        config_root / layer / f"{normalized.replace('-', '_')}.yaml",
        config_root / layer / f"{normalized.replace('_', '-')}.yaml",
        config_root / layer / normalized,
    ]
    for path in candidates:
        if path.is_file():
            return path
    available = sorted(p.stem for p in (config_root / layer).glob("*.yaml")) if (config_root / layer).is_dir() else []
    hint = f"; available {layer}: {', '.join(available)}" if available else ""
    raise FileNotFoundError(
        f"Cannot find {layer} config {spec!r} (checked path and {config_root / layer}){hint}"
    )


def list_config_presets(layer: str, *, config_root: Path = CONFIG_ROOT) -> list[str]:
    folder = config_root / layer
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.glob("*.yaml"))


def parse_eval_override(item: str) -> tuple[str, Any]:
    """Parse a CLI ``key=value`` evaluation override into typed Python values."""
    if "=" not in item:
        raise ValueError(f"--eval override must be in key=value format: {item!r}")
    key, raw_value = item.split("=", 1)
    key = key.strip()
    raw_value = raw_value.strip()
    if not key:
        raise ValueError(f"--eval key cannot be empty: {item!r}")
    # Try JSON literal first (handles booleans, numbers, arrays, null, objects)
    try:
        return key, json.loads(raw_value)
    except json.JSONDecodeError:
        pass
    if "," in raw_value:
        return key, [part.strip() for part in raw_value.split(",") if part.strip()]
    return key, raw_value


def _load_yaml_with_extends(path: Path, *, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    visited = set() if seen is None else set(seen)
    if resolved in visited:
        raise ValueError(f"Circular config extends detected at {resolved}")
    visited.add(resolved)

    raw = _read_yaml_mapping(resolved)
    extends = raw.pop("extends", None)
    if not extends:
        return raw
    if isinstance(extends, (str, Path)):
        parents = [extends]
    elif isinstance(extends, list):
        parents = extends
    else:
        raise ValueError(f"{path}: extends must be a path or list of paths")

    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            candidate = resolved.parent / parent_path
            parent_path = candidate if candidate.is_file() else parent_path
        merged = deep_merge(merged, _load_yaml_with_extends(parent_path, seen=visited))
    return deep_merge(merged, raw)


def _apply_cli_overrides(
    config: dict[str, Any],
    *,
    provider: str | Path | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    agent: str | Path | None = None,
    predictions: str | Path | None = None,
    limit: int | None = None,
    task_ids: Sequence[str] | None = None,
    smoke: bool = False,
    eval_overrides: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    on_existing: str | None = None,
    config_root: Path = CONFIG_ROOT,
) -> dict[str, Any]:
    merged = deepcopy(config)

    if agent is not None:
        agent_str = str(agent)
        try:
            agent_layer = _read_yaml_mapping(
                resolve_layer_path(agent_str, layer="agents", config_root=config_root)
            )
            agent_cfg = agent_layer.get("agent", agent_layer)
            # Replace agent section cleanly when switching architecture presets
            merged["agent"] = deepcopy(agent_cfg)
        except FileNotFoundError:
            merged["agent"] = {"name": agent_str}

    if provider is not None:
        provider_str = str(provider)
        try:
            prov_layer = _read_yaml_mapping(
                resolve_layer_path(provider_str, layer="providers", config_root=config_root)
            )
            prov_cfg = prov_layer.get("provider", prov_layer)
            # Replace provider section cleanly when switching provider presets
            merged["provider"] = deepcopy(prov_cfg)
        except FileNotFoundError:
            merged["provider"] = {"name": provider_str}

    if predictions is not None:
        merged.setdefault("agent", {})["predictions"] = str(predictions)
    if model is not None:
        merged.setdefault("provider", {})["model"] = model
    if base_url is not None:
        merged.setdefault("provider", {})["base_url"] = base_url
    if api_key_env is not None:
        merged.setdefault("provider", {})["api_key_env"] = api_key_env

    task_section = merged.setdefault("task", {})
    if smoke and "smoke_selection" in task_section:
        task_section["selection"] = deepcopy(task_section["smoke_selection"])

    if task_ids:
        # Explicit CLI task-id selection supersedes frozen selection for ad-hoc subsets
        task_section.pop("selection", None)
        task_section["task_ids"] = list(task_ids)

    if limit is not None:
        # When limiting a frozen-selection task via CLI, preserve the exact frozen
        # roster order by extracting its first N IDs before lifting task.selection.
        selection = task_section.get("selection")
        if isinstance(selection, Mapping) and isinstance(selection.get("path"), str):
            roster_path = Path(selection["path"])
            if roster_path.is_file():
                roster_ids: list[str] = []
                with roster_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                            roster_ids.append(rec["id"])
                        if len(roster_ids) >= limit:
                            break
                task_section.pop("selection", None)
                task_section["task_ids"] = roster_ids
                task_section["limit"] = None
            else:
                task_section.pop("selection", None)
                task_section["limit"] = limit
        else:
            task_section["limit"] = limit

    # Strip non-runtime helper metadata once resolved
    task_section.pop("smoke_selection", None)

    if eval_overrides:
        evaluation = merged.setdefault("evaluation", {})
        for key, value in eval_overrides.items():
            evaluation[key] = value

    run_section = merged.setdefault("run", {})
    if output_dir is not None:
        run_section["output_dir"] = str(output_dir)
    if run_name is not None:
        run_section["run_name"] = run_name
    if on_existing is not None:
        run_section["on_existing"] = on_existing

    return merged


def compose_experiment_config(
    *,
    task: str | Path,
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
    config_root: Path = CONFIG_ROOT,
) -> dict[str, Any]:
    """Assemble a full validated experiment config from orthogonal YAML layers."""
    merged: dict[str, Any] = {}
    defaults_path = config_root / "defaults.yaml"
    if defaults_path.is_file():
        merged = deep_merge(merged, _read_yaml_mapping(defaults_path))

    task_path = resolve_layer_path(task, layer="tasks", config_root=config_root)
    task_doc = _load_yaml_with_extends(task_path)

    # Extract optional recommended preset hints stored in task YAML
    recommended_agent = task_doc.pop("default_agent", None)
    recommended_provider = task_doc.pop("default_provider", None)
    merged = deep_merge(merged, task_doc)

    effective_agent = agent or recommended_agent or merged.get("agent", {}).get("name") or "direct"
    effective_provider = provider or recommended_provider or merged.get("provider", {}).get("name") or "deepseek"

    # Load agent layer if not already explicitly provided via agent preset
    if "agent" not in merged or agent is not None or recommended_agent is not None:
        try:
            agent_layer = _read_yaml_mapping(
                resolve_layer_path(effective_agent, layer="agents", config_root=config_root)
            )
            base_agent = agent_layer.get("agent", agent_layer)
            if agent is not None:
                merged["agent"] = deepcopy(base_agent)
            else:
                merged["agent"] = deep_merge(base_agent, merged.get("agent", {}))
        except FileNotFoundError:
            merged.setdefault("agent", {})["name"] = str(effective_agent)

    if "provider" not in merged or provider is not None or recommended_provider is not None:
        try:
            prov_layer = _read_yaml_mapping(
                resolve_layer_path(effective_provider, layer="providers", config_root=config_root)
            )
            base_provider = prov_layer.get("provider", prov_layer)
            if provider is not None:
                merged["provider"] = deepcopy(base_provider)
            else:
                merged["provider"] = deep_merge(base_provider, merged.get("provider", {}))
        except FileNotFoundError:
            merged.setdefault("provider", {})["name"] = str(effective_provider)

    # Apply task-recommended token budgets unless explicitly overridden by a user flag
    task_token_defaults = merged.pop("token_defaults", None)
    if isinstance(task_token_defaults, Mapping):
        if "provider_max_tokens" in task_token_defaults:
            merged.setdefault("provider", {})["max_tokens"] = int(
                task_token_defaults["provider_max_tokens"]
            )
        if "agent_max_tokens" in task_token_defaults:
            merged.setdefault("agent", {}).setdefault(
                "max_tokens", int(task_token_defaults["agent_max_tokens"])
            )
        agent_name = str(merged.get("agent", {}).get("name", "direct"))
        if (
            "max_reasoning_tokens" in task_token_defaults
            and "max_reasoning_tokens" in AGENT_ALLOWED_FIELDS.get(agent_name, frozenset())
        ):
            merged["agent"]["max_reasoning_tokens"] = int(
                task_token_defaults["max_reasoning_tokens"]
            )

    merged = _apply_cli_overrides(
        merged,
        provider=None,  # already applied above
        agent=None,     # already applied above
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
        config_root=config_root,
    )
    return validate_experiment_config(merged, source=task_path)


def _validate_agent_config(
    agent: dict[str, Any],
    *,
    agent_name: str,
    source: str | Path,
) -> None:
    allowed_fields = AGENT_ALLOWED_FIELDS[agent_name]
    unsupported_fields = sorted(set(agent) - allowed_fields)
    if unsupported_fields:
        fields = ", ".join(f"agent.{field}" for field in unsupported_fields)
        raise ValueError(
            f"{source}: {fields} would be ignored by agent.name={agent_name}; "
            f"supported fields are {', '.join(sorted(allowed_fields))}"
        )

    if "predictions" in agent:
        predictions = agent["predictions"]
        if predictions is not None and (
            not isinstance(predictions, (str, Path)) or not str(predictions).strip()
        ):
            raise ValueError(
                f"{source}: agent.predictions must be a non-empty path or null"
            )

    for field in sorted(POSITIVE_INTEGER_FIELDS):
        if field not in agent:
            continue
        value = agent[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{source}: agent.{field} must be a positive integer")

    for field in sorted(OPTIONAL_POSITIVE_INTEGER_FIELDS):
        if field not in agent:
            continue
        value = agent[field]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(
                f"{source}: agent.{field} must be a positive integer or null"
            )

    if "samples" in agent:
        samples = agent["samples"]
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
            raise ValueError(
                f"{source}: agent.samples must be an integer of at least 2"
            )

    for field in ("reasoning_temperature", "final_temperature"):
        if field not in agent:
            continue
        value = agent[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            or value < 0
        ):
            raise ValueError(
                f"{source}: agent.{field} must be a non-negative finite number"
            )

    if agent_name in SAMPLED_AGENTS:
        reasoning_temperature = float(agent.get("reasoning_temperature", 0.7))
        if reasoning_temperature <= 0:
            raise ValueError(
                f"{source}: agent.reasoning_temperature must be non-zero "
                f"for agent.name={agent_name}"
            )

    if "prompt_version" in agent and (
        not isinstance(agent["prompt_version"], str)
        or agent["prompt_version"] != DEFAULT_PROMPT_VERSION
    ):
        raise ValueError(
            f"{source}: agent.prompt_version must be {DEFAULT_PROMPT_VERSION}; "
            "legacy prompt versions have been removed; use the current version for a new run"
        )

    if "trace" in agent and (
        not isinstance(agent["trace"], str)
        or agent["trace"] not in {"off", "summary", "full"}
    ):
        raise ValueError(f"{source}: agent.trace must be off, summary, or full")

    if "max_format_repairs" in agent:
        max_format_repairs = agent["max_format_repairs"]
        if (
            isinstance(max_format_repairs, bool)
            or not isinstance(max_format_repairs, int)
            or max_format_repairs not in {0, 1}
        ):
            raise ValueError(f"{source}: agent.max_format_repairs must be 0 or 1")

    if "selection_seed" in agent:
        selection_seed = agent["selection_seed"]
        if isinstance(selection_seed, bool) or not isinstance(selection_seed, int):
            raise ValueError(f"{source}: agent.selection_seed must be an integer")


def load_experiment_config(
    path: str | Path,
    *,
    provider: str | Path | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    agent: str | Path | None = None,
    predictions: str | Path | None = None,
    limit: int | None = None,
    task_ids: Sequence[str] | None = None,
    smoke: bool = False,
    eval_overrides: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    on_existing: str | None = None,
) -> dict[str, Any]:
    config_path = Path(path)
    raw = _load_yaml_with_extends(config_path)
    raw.pop("default_agent", None)
    raw.pop("default_provider", None)
    raw.pop("token_defaults", None)
    if any(
        val is not None and val is not False
        for val in (
            provider,
            model,
            base_url,
            api_key_env,
            agent,
            predictions,
            limit,
            task_ids,
            smoke,
            eval_overrides,
            output_dir,
            run_name,
            on_existing,
        )
    ):
        raw = _apply_cli_overrides(
            raw,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            agent=agent,
            predictions=predictions,
            limit=limit,
            task_ids=task_ids,
            smoke=smoke,
            eval_overrides=eval_overrides,
            output_dir=output_dir,
            run_name=run_name,
            on_existing=on_existing,
        )
    else:
        if isinstance(raw.get("task"), dict):
            raw["task"].pop("smoke_selection", None)
    return validate_experiment_config(raw, source=config_path)


def validate_experiment_config(
    raw: dict[str, Any],
    *,
    source: str | Path = "<config>",
) -> dict[str, Any]:
    for section in REQUIRED_SECTIONS:
        if section not in raw:
            raise ValueError(f"{source}: missing required section: {section}")
        if not isinstance(raw[section], dict):
            raise ValueError(f"{source}: section {section} must be a mapping")

    task = raw["task"]
    family = task.get("family")
    if not isinstance(family, str) or not family:
        choices = ", ".join(list_task_families())
        raise ValueError(f"{source}: task.family must be one of: {choices}")
    try:
        canonical_family = canonical_family_name(family)
    except ValueError as exc:
        choices = ", ".join(list_task_families())
        raise ValueError(f"{source}: task.family must be one of: {choices}") from exc
    task["family"] = canonical_family
    task_adapter = get_task(canonical_family)

    # Delegate task-specific evaluation validation to the task adapter (zero branching).
    evaluation = raw.get("evaluation")
    if evaluation is None:
        raw["evaluation"] = {}
    elif not isinstance(evaluation, dict):
        raise ValueError(f"{source}: evaluation must be a mapping")
    else:
        raw["evaluation"] = task_adapter.validate_evaluation_config(evaluation)

    task_ids = task.get("task_ids", [])
    if task_ids is None:
        task["task_ids"] = []
    elif not isinstance(task_ids, list) or not all(
        isinstance(item, str) for item in task_ids
    ):
        raise ValueError(f"{source}: task.task_ids must be a list of strings")

    limit = task.get("limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"{source}: task.limit must be a positive integer or null")

    sampling = task.get("sampling")
    if sampling is not None:
        if not isinstance(sampling, dict):
            raise ValueError(f"{source}: task.sampling must be a mapping")
        sampling.setdefault("enabled", False)
        sampling.setdefault("seed", 42)
        sampling.setdefault("count", 10)
        sampling.setdefault("strategy", "random")
        if not isinstance(sampling["enabled"], bool):
            raise ValueError(f"{source}: task.sampling.enabled must be boolean")
        if isinstance(sampling["seed"], bool) or not isinstance(sampling["seed"], int):
            raise ValueError(f"{source}: task.sampling.seed must be an integer")
        if (
            isinstance(sampling["count"], bool)
            or not isinstance(sampling["count"], int)
            or sampling["count"] < 1
        ):
            raise ValueError(f"{source}: task.sampling.count must be positive")
        if sampling["strategy"] not in {
            "random",
            "stratified",
            "proportional",
            "paired-random",
            "paired-stratified",
        }:
            raise ValueError(
                f"{source}: task.sampling.strategy must be random, stratified, "
                "proportional, paired-random, or paired-stratified"
            )

    agent = raw["agent"]
    agent_name = agent.get("name", "direct")
    if agent_name not in AGENT_NAMES:
        choices = ", ".join(AGENT_NAMES)
        raise ValueError(f"{source}: agent.name must be one of: {choices}")
    agent["name"] = agent_name
    _validate_agent_config(agent, agent_name=agent_name, source=source)

    provider = raw["provider"]
    if "name" not in provider:
        provider["name"] = "generic"
    if "supports_vision" in provider and provider["supports_vision"] is not None:
        if not isinstance(provider["supports_vision"], bool):
            raise ValueError(f"{source}: provider.supports_vision must be boolean or null")
    max_retries = provider.get("max_retries")
    if max_retries is not None and (
        isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or max_retries < 0
    ):
        raise ValueError(
            f"{source}: provider.max_retries must be a non-negative integer"
        )
    for field in (
        "retry_initial_backoff_seconds",
        "retry_max_backoff_seconds",
    ):
        value = provider.get(field)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            or value < 0
        ):
            raise ValueError(
                f"{source}: provider.{field} must be a non-negative number"
            )
    initial_backoff = provider.get("retry_initial_backoff_seconds")
    maximum_backoff = provider.get("retry_max_backoff_seconds")
    effective_initial_backoff = (
        1.0 if initial_backoff is None else float(initial_backoff)
    )
    effective_maximum_backoff = (
        30.0 if maximum_backoff is None else float(maximum_backoff)
    )
    if effective_maximum_backoff < effective_initial_backoff:
        raise ValueError(
            f"{source}: provider.retry_max_backoff_seconds must be greater than "
            "or equal to provider.retry_initial_backoff_seconds"
        )

    run = raw["run"]
    if "output_dir" not in run:
        run["output_dir"] = "runs"
    on_existing = run.setdefault("on_existing", "error")
    if on_existing not in {"error", "resume"}:
        raise ValueError(f"{source}: run.on_existing must be error or resume")
    run_name = run.get("run_name")
    if run_name is not None and (not isinstance(run_name, str) or not run_name.strip()):
        raise ValueError(f"{source}: run.run_name must be a non-empty string or null")
    if isinstance(run_name, str) and (
        run_name in {".", ".."}
        or Path(run_name).is_absolute()
        or Path(run_name).name != run_name
        or "/" in run_name
        or "\\" in run_name
    ):
        raise ValueError(f"{source}: run.run_name must be a single directory name")
    if on_existing == "resume" and run_name is None:
        raise ValueError(
            f"{source}: run.run_name is required when run.on_existing=resume"
        )

    return raw
