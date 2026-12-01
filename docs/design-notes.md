# Design Notes

## Evaluation Loop

All task families follow one unified, capability-driven lifecycle:

```text
layered config (defaults + task + agent + provider + CLI overrides)
  -> BenchmarkTask adapter (declarative capabilities: direct/rules/history/multimodal)
  -> task loading & selection (ID filter / sampling / frozen roster / limit)
  -> capability safety checks (vision support & message-history interface)
  -> CheckpointRun initialization (RunLock + manifest.json + resolved_config.yaml)
  -> AgentRuntime + OpenAICompatibleClient
  -> task-family evaluator & exact symbolic/algorithmic oracle
  -> atomic per-item predictions.jsonl + results.json + summary.txt
  -> offline four-dimensional scoring (minibench score-suite)
```

The architecture separates transport (`OpenAICompatibleClient`), reasoning strategy (`agents/`), declarative orchestration (`core/task.py`, `core/checkpoint.py`, `tasks/`, `experiments/runner.py`), domain rules & verifiers (`datasets/`), and offline capability scoring (`scoring/`).

## Declarative Task Assembly

Rather than branching on task names inside the runner, config validator, or CLI, every task family subclasses `minibench.core.task.BenchmarkTask`, declares its capability flags (`direct`, `rules`, `history`, `multimodal`, `resumable`, `frozen_selection`, `external_engine`), and registers itself via `@register_task`:

- `src/minibench/core/task.py`: `BenchmarkTask` base class, `TaskCapabilities`, and default lifecycle hooks.
- `src/minibench/core/checkpoint.py`: unified `CheckpointRun` crash-safe storage, sidecar `RunLock`, atomic writes, and source/data/config fingerprinting.
- `src/minibench/tasks/`: concrete adapters for `zebra`, `one_stroke`, `xiangqi`, and `mahjong`, plus the `@register_task` registry.
- `src/minibench/experiments/runner.py`: single branch-free experiment runner operating purely on `BenchmarkTask` and `CheckpointRun`.

## Layered Configuration

`config/` is factored into orthogonal layers resolved in order:

1. `config/defaults.yaml`
2. `config/tasks/<task>.yaml` (14 canonical benchmark tracks)
3. `config/agents/<agent>.yaml` (9 agent reasoning architectures)
4. `config/providers/<provider>.yaml` (OpenAI-compatible transport presets + `supports_vision`)
5. Explicit CLI overrides (`--model`, `--limit`, `--smoke`, `--eval KEY=VALUE`, `--run-name`)

Standalone single-file configs (with optional `extends: [...]`) remain supported via `minibench run-config`.

## Code Ownership

- `cli.py` & `commands/{run,scoring,tools}.py`: unified CLI surface (`list`, `run`, `run-suite`, `run-config`, `score-suite`, `tools`).
- `evaluate.py`: high-level Python API (`run_task_preset`, `run_config`, `run_experiment`).
- `factory/{config,agents,providers}.py`: layered config composition/validation, agent assembly, and standard-library HTTP transport.
- `core/{task,checkpoint,agent,runtime,prompts,metrics,multimodal}.py`: shared protocols, V2 prompt registry, execution budgets, and unified crash-safe checkpointing.
- `tasks/`: declarative task adapters (`@register_task`).
- `datasets/`: core benchmark data formats, prompts, rules, verifiers, and renderers.
- `scoring/`: offline read-only v2.1.0 four-dimensional scoring, bootstrap confidence intervals, and reports.
- `tools/data/`: offline dataset builders and independent release validators.
- `scripts/`: `run_all.sh` (full 14-track suite) and `run_tasks.sh` (customizable multi-task selection).
