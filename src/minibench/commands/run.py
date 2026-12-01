"""Unified benchmark execution and discovery CLI commands."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import yaml

from minibench.evaluate import run_config, run_experiment, run_task_preset
from minibench.factory.agents import AGENT_NAMES
from minibench.factory.config import (
    compose_experiment_config,
    list_config_presets,
    load_experiment_config,
    parse_eval_override,
)
from minibench.factory.providers import PROVIDERS
from minibench.tasks import list_tasks


def _parse_eval_overrides(items: list[str] | None) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for item in items or []:
        key, value = parse_eval_override(item)
        overrides[key] = value
    return overrides


def _add_common_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agent",
        default=None,
        help="Agent architecture preset name or YAML path (e.g. direct, cot, tot).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Provider preset name or YAML path (e.g. deepseek, qwen, generic).",
    )
    parser.add_argument("--model", default=None, help="Override provider.model.")
    parser.add_argument("--base-url", default=None, help="Override provider.base_url.")
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Override provider.api_key_env.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Offline prediction JSONL file (disables API calls).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of evaluated tasks (for smoke runs or sampling).",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=None,
        help="Evaluate only the specified task ID (repeatable).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use the task's frozen smoke roster when available.",
    )
    parser.add_argument(
        "--eval",
        dest="eval_overrides",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Override evaluation.<KEY>=<VALUE> (repeatable; accepts JSON or CSV).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root directory for run artifacts (default: runs).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Explicit run directory name under output_dir.",
    )
    parser.add_argument(
        "--on-existing",
        choices=("error", "resume"),
        default=None,
        help="Behavior when run_dir already exists: error or resume.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved YAML configuration and exit without calling models.",
    )


def _cmd_list(args: argparse.Namespace) -> int:
    payload = {
        "task_families": [
            {
                "family": task.family,
                "game": task.game,
                "default_data_path": task.default_data_path.as_posix(),
                "capabilities": task.capabilities.to_dict(),
                "description": task.description,
            }
            for task in list_tasks()
        ],
        "task_presets": list_config_presets("tasks"),
        "agent_presets": list_config_presets("agents") or list(AGENT_NAMES),
        "provider_presets": list_config_presets("providers") or sorted(PROVIDERS),
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print("Registered Task Families:")
    for item in payload["task_families"]:
        caps = item["capabilities"]
        dims = ",".join(caps["dimensions"]) or "-"
        flags = [
            name
            for name in ("direct", "rules", "history", "multimodal", "frozen_selection", "external_engine")
            if caps[name]
        ]
        print(f"  - {item['family']:24s} [{dims:7s}]  flags=({', '.join(flags)})")
    print("\nTask Presets (config/tasks/):")
    for preset in payload["task_presets"]:
        print(f"  - {preset}")
    print("\nAgent Architectures:")
    print("  " + ", ".join(AGENT_NAMES))
    print("\nProvider Presets:")
    print("  " + ", ".join(payload["provider_presets"]))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        eval_overrides = _parse_eval_overrides(args.eval_overrides)
        config = compose_experiment_config(
            task=args.task,
            agent=args.agent,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            predictions=args.predictions,
            limit=args.limit,
            task_ids=args.task_id,
            smoke=args.smoke,
            eval_overrides=eval_overrides,
            output_dir=args.output_dir,
            run_name=args.run_name,
            on_existing=args.on_existing,
        )
        if args.dry_run:
            print(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
            return 0
        result = run_experiment(config)
    except (FileNotFoundError, FileExistsError, KeyError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"run failed: {exc}") from exc
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_run_config(args: argparse.Namespace) -> int:
    try:
        eval_overrides = _parse_eval_overrides(args.eval_overrides)
        config = load_experiment_config(
            args.config,
            agent=args.agent,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            predictions=args.predictions,
            limit=args.limit,
            task_ids=args.task_id,
            smoke=args.smoke,
            eval_overrides=eval_overrides or None,
            output_dir=args.output_dir,
            run_name=args.run_name,
            on_existing=args.on_existing,
        )
        if args.dry_run:
            print(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
            return 0
        result = run_experiment(config)
    except (FileNotFoundError, FileExistsError, KeyError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"config evaluation failed: {exc}") from exc
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_run_suite(args: argparse.Namespace) -> int:
    try:
        eval_overrides = _parse_eval_overrides(args.eval_overrides)
        if args.all:
            task_list = list_config_presets("tasks")
        else:
            raw_items: list[str] = []
            for entry in args.tasks or []:
                raw_items.extend(part.strip() for part in entry.split(",") if part.strip())
            task_list = list(dict.fromkeys(raw_items))
        if not task_list:
            raise ValueError("specify --all or at least one task via --tasks")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        suite_results: dict[str, Any] = {}
        for preset in task_list:
            run_name = (
                f"{args.run_name}__{Path(preset).stem}"
                if args.run_name
                else f"{Path(preset).stem}__{args.agent or 'default'}__{stamp}"
            )
            config = compose_experiment_config(
                task=preset,
                agent=args.agent,
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                predictions=args.predictions,
                limit=args.limit,
                task_ids=args.task_id,
                smoke=args.smoke,
                eval_overrides=eval_overrides,
                output_dir=args.output_dir,
                run_name=run_name,
                on_existing=args.on_existing,
            )
            if args.text_only:
                from minibench.tasks import get_task

                adapter = get_task(config["task"]["family"])
                data_path = Path(config["task"].get("path") or adapter.default_data_path)
                loaded = adapter.load_tasks(data_path)
                selected = adapter.select_tasks(loaded, config["task"], config["evaluation"], data_path)
                if adapter.requires_vision(selected, config["evaluation"]):
                    suite_results[preset] = {"skipped": True, "reason": "requires_vision"}
                    continue
            if args.dry_run:
                suite_results[preset] = config
            else:
                suite_results[preset] = run_experiment(config)
    except (FileNotFoundError, FileExistsError, KeyError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"suite evaluation failed: {exc}") from exc

    if args.dry_run:
        print(yaml.safe_dump(suite_results, sort_keys=False, allow_unicode=True))
    else:
        print(json.dumps(suite_results, indent=2, ensure_ascii=False))
    return 0


def register_commands(subparsers: argparse._SubParsersAction) -> None:
    list_parser = subparsers.add_parser(
        "list",
        help="List registered task families, capability flags, presets, agents, and providers.",
    )
    list_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    list_parser.set_defaults(func=_cmd_list)

    run_parser = subparsers.add_parser(
        "run",
        help="Run one benchmark task by composing task + agent + provider config layers.",
    )
    run_parser.add_argument(
        "--task",
        required=True,
        help="Task preset name (e.g. zebra_direct) or YAML path.",
    )
    _add_common_override_args(run_parser)
    run_parser.set_defaults(func=_cmd_run)

    run_config_parser = subparsers.add_parser(
        "run-config",
        help="Run an experiment from a standalone YAML config file (with optional overrides).",
    )
    run_config_parser.add_argument("config", type=Path)
    _add_common_override_args(run_config_parser)
    run_config_parser.set_defaults(func=_cmd_run_config)

    run_suite_parser = subparsers.add_parser(
        "run-suite",
        help="Run multiple benchmark tasks sequentially across any registered game family.",
    )
    run_suite_parser.add_argument(
        "--tasks",
        action="append",
        default=None,
        help="Comma-separated or repeatable list of task presets/YAML paths.",
    )
    run_suite_parser.add_argument(
        "--all",
        action="store_true",
        help="Run all task presets defined under config/tasks/.",
    )
    run_suite_parser.add_argument(
        "--text-only",
        action="store_true",
        help="Automatically skip tasks whose selected modes require vision input.",
    )
    _add_common_override_args(run_suite_parser)
    run_suite_parser.set_defaults(func=_cmd_run_suite)
