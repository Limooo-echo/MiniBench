# Changelog

## Unreleased — open-source unification & declarative architecture

- Introduced the declarative `BenchmarkTask` base class (`core/task.py`),
  capability flags (`direct`, `rules`, `history`, `multimodal`, `resumable`,
  `frozen_selection`, `external_engine`), and `@register_task` plugin registry
  under `src/minibench/tasks/`. Eliminated task-name branching from the runner,
  config validator, and CLI.
- Consolidated four per-family checkpointing implementations into a single
  crash-safe `CheckpointRun` engine in `core/checkpoint.py` writing uniform
  `manifest.json`, `resolved_config.yaml`, `run_state.json`, `predictions.jsonl`,
  `results.json`, and `summary.txt` artifacts across all task families.
- Added pre-flight capability guards blocking text-only providers (e.g. DeepSeek)
  from vision-requiring runs before any paid API call is issued.
- Reorganized `config/` into orthogonal composable layers (`defaults.yaml`,
  `providers/`, `agents/`, `tasks/` [14 canonical tracks], `scoring/`) and removed
  legacy ad-hoc configs under `config/experiments/`.
- Unified the CLI into `minibench {list, run, run-suite, run-config, score-suite, tools}`
  and removed legacy fragmented `evaluate-*` / `run-task` commands.
- Streamlined `scripts/` to exactly two shell launchers (`scripts/run_all.sh`
  and `scripts/run_tasks.sh`), moved offline dataset builders and release
  validators to `tools/data/`, and removed one-off server/WSL scripts and
  unused `datasets/zebra/qwen_client.py`.
- Rewrote `README.md` in academic paper style for open-source release while
  keeping all core benchmark datasets, task prompts, and v2.1.0 four-dimensional
  scoring mechanics completely unchanged.

## Unreleased — project organization

- Unified shared Agent prompts on V2 and removed V1 execution templates and
  branches. Existing V2 and task prompt text is unchanged. V1 result artifacts
  remain readable; migrate V1 configs to V2 in a new run directory rather than
  resuming or relabeling old runs. Mahjong configs now use the V2 stage contract.
- Zebra WSL launchers respect the activated/documented Python environment and
  `MINIBENCH_PYTHON`, with the old `.venv-wsl` retained as a fallback. Resume
  launchers handle help, missing arguments and options before the batch path.
- Corrected the default Zebra CoT run label to `zebra-cot-100`; existing archived
  run directories are unchanged. Task prompts and agent selection are unchanged.
- Fixed Zebra JSON extraction for quoted braces and escaped quotes, and rejected
  incompatible Qwen stage-journal schemas before replay. Reused Agent runtimes
  must agree with the Agent's prompt version so trace metadata stays accurate.
- One-stroke multimodal scoring now requires the canonical `solvable` and `path`
  fields to be correct; legacy direct-answer aliases cannot override them.
- Split CLI handlers into `commands/` and experiment orchestration into
  `experiments/`. Removed `factory.experiments`; use the new modules directly.
- Removed the deprecated `openai-compatible` agent name and
  `OpenAICompatibleAgent`. Use `passthrough`, or compose `OpenAICompatibleClient`
  with an existing Agent. Transport and reasoning algorithms are unchanged.
- Removed duplicate `one_stroke.yaml`; use `one_stroke_direct.yaml`.
  Task data, experimental settings, prompt versions and prompt text are unchanged.
- Run fingerprints include the extracted orchestration modules. Existing
  results remain readable, but resume requires the same source fingerprint.
  Zebra uses only its current sidecar lock; obsolete `.run.lock` entries are
  treated as unexpected files, never silently reused or removed.
- Removed hand-written old folder/agent aliases from result plots. Visualization
  helpers scope their font settings locally, close their figures and accept
  filename-only output paths.

## 0.2.0 — 2026-08-19

Breaking Xiangqi schema and interface release.

- Replaced D3, C2, H2, and M2 public task names with
  `xiangqi-mate-in-one`, `xiangqi-rule-variants`, `xiangqi-history`, and
  `xiangqi-multimodal`. The old names are not runtime aliases.
- Converted all 1,000 formal records to schema version 2 with FEN-only board
  persistence, normalized oracle fields, readable enums, and clean tags.
- Added a complete v1→v2 mapping and a safe JSON/JSONL/run-directory migration
  command that preserves raw model text.
- Replaced ambiguous `variant_a/b/c`, `img_cn`, `img_ab`, `full`, and
  `agent_only` values with descriptive enums.
- Added four executable YAML configs, unified task/suite commands, deterministic
  in-memory sampling, standardized run artifacts, terminal/JSON/PNG inspection,
  and a self-contained 1,000-task HTML gallery.
- Bundled OFL-licensed Noto Sans CJK SC Regular/Bold glyph subsets and routed
  Xiangqi rendering through package-owned font paths.
- Reworked image regression checks to compare decoded pixels and emit expected,
  actual, diff, dependency, and font diagnostics. The two earlier CI failures
  were PNG byte-encoding differences, not GitHub Actions service failures.
- Pinned Python 3.10.20 and the CI dependency stack; constrained NumPy below 2
  for the legacy Gym dependency; moved official JavaScript actions to Node 24
  releases pinned by immutable commit SHA.
