"""Declarative BenchmarkTask adapters for Xiangqi (Chinese Chess) v2 tracks."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from minibench.core.agent import Agent
from minibench.core.checkpoint import (
    atomic_write_json,
    atomic_write_text,
    fingerprint_payload,
    git_metadata,
    plain_value,
    read_json_object,
    sha256_file,
)
from minibench.core.task import (
    BenchmarkTask,
    ResultCallback,
    WorkItemStartCallback,
    WorkKey,
    extract_task_id,
    select_tasks_by_ids,
)
from minibench.tasks import register_task


class _BaseXiangqiTask(BenchmarkTask):
    """Shared frozen-selection, sampling, and provenance helpers for Xiangqi v2."""

    game = "xiangqi"
    frozen_selection = True
    resumable = True
    extra_allowed_artifacts = frozenset({"selected_tasks.jsonl", "run_metadata.json"})
    use_task_objects: bool = True

    def validate_evaluation_config(
        self,
        evaluation_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        from minibench.datasets.xiangqi.runtime import validate_evaluation_config

        cfg = super().validate_evaluation_config(evaluation_config)
        validate_evaluation_config(self.family, cfg)
        return cfg

    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        from minibench.datasets.xiangqi.dataset import xiangqi_task_from_dict
        from minibench.datasets.xiangqi.schema import FAMILY_PATHS, load_records, runtime_dict

        source = Path(path) if path is not None else FAMILY_PATHS[self.family]
        records = load_records(source, expected_family=self.family)
        if self.use_task_objects:
            return [xiangqi_task_from_dict(record) for record in records]
        return [runtime_dict(record) for record in records]

    def select_tasks(
        self,
        tasks: list[Any],
        task_config: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
        data_path: Path,
    ) -> list[Any]:
        selection = task_config.get("selection")
        if selection is not None:
            return self._select_frozen_roster(tasks, task_config, data_path)
        selected = select_tasks_by_ids(tasks, task_config.get("task_ids") or [])
        sampling = task_config.get("sampling") or {}
        if sampling.get("enabled"):
            selected = self.sample_tasks(
                selected,
                count=int(sampling["count"]),
                seed=int(sampling["seed"]),
                strategy=str(sampling.get("strategy", "family-default")),
            )
        limit = task_config.get("limit")
        if limit is not None:
            selected = self.apply_limit(selected, int(limit))
        if not selected:
            raise ValueError(f"{self.family}: requires at least one selected task")
        return selected

    def _select_frozen_roster(
        self,
        tasks: list[Any],
        task_config: Mapping[str, Any],
        data_path: Path,
    ) -> list[Any]:
        from minibench.datasets.xiangqi.schema import load_records

        selection = task_config["selection"]
        if (
            not isinstance(selection, Mapping)
            or not isinstance(selection.get("path"), str)
            or not isinstance(selection.get("sha256"), str)
        ):
            raise ValueError("task.selection needs path and sha256")
        if (
            task_config.get("task_ids")
            or task_config.get("limit") is not None
            or (task_config.get("sampling") or {}).get("enabled")
        ):
            raise ValueError(
                "task.selection cannot be combined with task_ids, limit, or sampling"
            )
        roster_path = Path(selection["path"])
        if sha256_file(roster_path) != selection["sha256"]:
            raise ValueError("task.selection sha256 mismatch")
        records = load_records(roster_path, expected_family=self.family)
        originals = {
            r["id"]: r for r in load_records(data_path, expected_family=self.family)
        }
        if not records:
            raise ValueError("task.selection must be nonempty")
        for record in records:
            if originals.get(record["id"]) != record:
                raise ValueError(
                    f"task.selection differs from the source dataset: {record['id']}"
                )
        indexed = {extract_task_id(t): t for t in tasks}
        return [indexed[r["id"]] for r in records]

    def sample_tasks(
        self,
        tasks: list[Any],
        *,
        count: int,
        seed: int,
        strategy: str = "family-default",
    ) -> list[Any]:
        from minibench.datasets.xiangqi.schema import sample_records

        indexed: dict[str, Any] = {}
        records: list[dict[str, Any]] = []
        for task in tasks:
            if isinstance(task, dict):
                record = {k: v for k, v in task.items() if k != "board"}
            else:
                record = {
                    "schema_version": task.schema_version,
                    "id": task.id,
                    "family": task.family,
                    "fen": task.fen,
                    "agent_color": task.agent_color,
                    "goal": "checkmate",
                    "max_plies": task.max_steps,
                    "difficulty": task.difficulty,
                    "piece_count": sum(v != 0 for row in task.board for v in row),
                    "oracle": task.oracle,
                    "tags": list(task.tags),
                }
            indexed[record["id"]] = task
            records.append(record)
        selected = sample_records(records, count=count, seed=seed, strategy=strategy)
        return [indexed[record["id"]] for record in selected]

    def prepare_run_dir(
        self,
        run_dir: Path,
        *,
        tasks: Sequence[Any],
        config: Mapping[str, Any],
        data_path: Path,
    ) -> None:
        selected_path = self._write_selected_tasks(run_dir, tasks, data_path)
        self._write_run_metadata(run_dir, config, data_path, selected_path)

    def _write_selected_tasks(
        self,
        run_dir: Path,
        tasks: Sequence[Any],
        data_path: Path,
    ) -> Path:
        from minibench.datasets.xiangqi.schema import load_records

        selected_ids = [extract_task_id(task) for task in tasks]
        records = load_records(data_path, expected_family=self.family)
        by_id = {record["id"]: record for record in records}
        missing = [tid for tid in selected_ids if tid not in by_id]
        if missing:
            raise ValueError(
                "selected Xiangqi tasks are absent from the source dataset: "
                + ", ".join(missing)
            )
        path = run_dir / "selected_tasks.jsonl"
        atomic_write_text(
            path,
            "".join(
                json.dumps(by_id[tid], ensure_ascii=False, sort_keys=True) + "\n"
                for tid in selected_ids
            ),
        )
        return path

    def _write_run_metadata(
        self,
        run_dir: Path,
        config: Mapping[str, Any],
        data_path: Path,
        selected_tasks_path: Path,
    ) -> None:
        from minibench.datasets.xiangqi.multimodal import XIANGQI_RENDERER_VERSION
        from minibench.datasets.xiangqi.schema import SCHEMA_VERSION

        data_bytes = data_path.read_bytes()
        dependencies: dict[str, str] = {}
        for dist in ("Pillow", "matplotlib", "networkx", "numpy", "PyYAML", "mahjong", "datasets"):
            try:
                dependencies[dist] = version(dist)
            except PackageNotFoundError:
                dependencies[dist] = "not-installed"
        resolved_bytes = yaml.safe_dump(
            plain_value(config), sort_keys=False, allow_unicode=True
        ).encode("utf-8")
        provider = config.get("provider") or {}
        model_request = {
            k: provider[k]
            for k in ("name", "model", "base_url", "api_version", "json_mode", "extra_body")
            if k in provider
        }
        git = git_metadata(Path.cwd())
        package_root = Path(__file__).resolve().parents[1]
        code_hashes = {
            p.relative_to(package_root).as_posix(): sha256_file(p)
            for p in sorted(package_root.rglob("*.py"))
        }
        metadata: dict[str, Any] = {
            "family": self.family,
            "protocol": {
                "version": "xiangqi-reasoning-v2",
                "evaluation": plain_value(config.get("evaluation") or {}),
            },
            "schema_version": SCHEMA_VERSION,
            "renderer_version": XIANGQI_RENDERER_VERSION,
            "data_file": data_path.as_posix(),
            "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
            "selected_tasks_file": selected_tasks_path.name,
            "selected_tasks_sha256": sha256_file(selected_tasks_path),
            "selected_record_count": sum(
                1
                for line in selected_tasks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ),
            "resolved_config_sha256": hashlib.sha256(resolved_bytes).hexdigest(),
            "dependencies": dependencies,
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "git_commit": git["head"],
                "git_dirty": git["dirty"],
                "source_files_sha256": code_hashes,
                "source_sha256": fingerprint_payload(code_hashes),
            },
            "model_request": model_request,
        }
        selection = (config.get("task") or {}).get("selection")
        if selection is not None:
            metadata["selection_file"] = str(selection["path"])
            metadata["selection_sha256"] = selection["sha256"]
        for prov_path in (
            data_path.parent / "provenance.json",
            data_path.parent.parent / "provenance.json",
        ):
            if prov_path.is_file():
                prov = read_json_object(prov_path)
                if prov.get("release_id"):
                    metadata["release_id"] = prov["release_id"]
                    metadata["protocol"]["release_id"] = prov["release_id"]
                    metadata["dataset_provenance_sha256"] = sha256_file(prov_path)
                    break
        evaluation = config.get("evaluation") or {}
        pikafish_path = evaluation.get("pikafish_path")
        uses_engine = self.external_engine and bool(
            evaluation.get("verify_with_pikafish", True)
        )
        if pikafish_path or uses_engine:
            from minibench.datasets.xiangqi.engines.pikafish import (
                pikafish_fingerprint,
                resolve_pikafish_executable,
            )

            try:
                executable = resolve_pikafish_executable(
                    pikafish_path, start_dir=Path.cwd()
                )
                metadata["pikafish"] = pikafish_fingerprint(executable)
            except (FileNotFoundError, RuntimeError, ValueError):
                metadata["pikafish"] = None
        else:
            metadata["pikafish"] = None
        atomic_write_json(run_dir / "run_metadata.json", metadata)

    def code_fingerprint_paths(self) -> list[Path]:
        root = Path(__file__).resolve().parents[1] / "datasets" / "xiangqi"
        return sorted(root.rglob("*.py"))


@register_task
class XiangqiMateInOneTask(_BaseXiangqiTask):
    family = "xiangqi-mate-in-one"
    default_data_path = Path("data/xiangqi/mate_in_one/tasks.jsonl")
    description = "Xiangqi strict mate-in-one tactical reasoning (D3)."
    use_task_objects = True

    direct = True
    rules = False
    history = False
    multimodal = False
    external_engine = True

    def __init__(self) -> None:
        from minibench.datasets.xiangqi.mate_in_one import MATE_IN_ONE_SYSTEM_PROMPT

        self.system_prompt = MATE_IN_ONE_SYSTEM_PROMPT
        super().__init__()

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
        from minibench.datasets.xiangqi.mate_in_one import evaluate_mate_in_one_tasks

        remaining = [
            t for t in tasks if not skip_keys or (extract_task_id(t), "single") not in skip_keys
        ]
        if not remaining:
            return []
        return evaluate_mate_in_one_tasks(
            remaining,
            agent,
            on_result=on_result,
            pikafish_path=evaluation_config.get("pikafish_path"),
            pikafish_binary_sha256=evaluation_config.get("pikafish_binary_sha256"),
            pikafish_nnue_sha256=evaluation_config.get("pikafish_nnue_sha256"),
            pikafish_depth=int(evaluation_config.get("pikafish_depth", 8)),
            pikafish_timeout=float(evaluation_config.get("pikafish_timeout", 60.0)),
        )

    def result_key(self, result: Any) -> WorkKey:
        tid = result["task_id"] if isinstance(result, Mapping) else result.task_id
        return (str(tid), "single")

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.xiangqi.mate_in_one import MateInOneResult

        return MateInOneResult(**raw)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.xiangqi.mate_in_one import summarize_mate_in_one

        return summarize_mate_in_one(results)

    def format_summary_text(
        self,
        summary: Mapping[str, Any],
        *,
        error: str | None = None,
    ) -> str:
        from minibench.datasets.xiangqi.runtime import display

        lines = [
            "Xiangqi Mate-in-One Evaluation",
            f"Total: {summary['total']} Evaluated: {summary['evaluated']} Missing: {summary['missing']}",
            f"Primary Mate@1: {display(summary['mate_at_one_rate'], '.1%')}",
            f"Legality: {display(summary['legality_rate'], '.1%')}",
        ]
        if error is not None:
            lines.append(f"status=interrupted error={error}")
        return "\n".join(lines) + "\n"


@register_task
class XiangqiRuleVariantsTask(_BaseXiangqiTask):
    family = "xiangqi-rule-variants"
    default_data_path = Path("data/xiangqi/rule_variants/tasks.jsonl")
    description = "Xiangqi counterfactual rule adaptation under fixed depth-3 oracle (C2)."
    use_task_objects = False

    direct = False
    rules = True
    history = False
    multimodal = False
    external_engine = False

    def __init__(self) -> None:
        from minibench.datasets.xiangqi.rule_variants import SYSTEM_PROMPT

        self.system_prompt = SYSTEM_PROMPT
        super().__init__()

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
        from minibench.datasets.xiangqi.rule_variants import evaluate_rule_variant_tasks

        remaining = [
            t for t in tasks if not skip_keys or (extract_task_id(t), "single") not in skip_keys
        ]
        if not remaining:
            return []
        return evaluate_rule_variant_tasks(
            remaining,
            agent,
            on_result=on_result,
            oracle_depth=int(evaluation_config.get("oracle_depth", 3)),
        )

    def result_key(self, result: Any) -> WorkKey:
        tid = result["id"] if isinstance(result, Mapping) else result.id
        return (str(tid), "single")

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.xiangqi.rule_variants import RuleVariantResult

        return RuleVariantResult(**raw)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.xiangqi.rule_variants import summarize_rule_variants

        summary = summarize_rule_variants(results)
        summary["by_ruleset"] = {
            ruleset: summarize_rule_variants([r for r in results if r.ruleset == ruleset])
            for ruleset in sorted({r.ruleset for r in results})
        }
        return summary

    def format_summary_text(
        self,
        summary: Mapping[str, Any],
        *,
        error: str | None = None,
    ) -> str:
        from minibench.datasets.xiangqi.runtime import display

        lines = [
            "Xiangqi Rule Variants Evaluation",
            f"Total: {summary['total']} Missing: {summary['missing']}",
        ]
        for group, values in summary.get("by_ruleset", {}).items():
            lines.append(
                f"{group}: success={display(values['success_rate'], '.1%')} "
                f"utility_regret={display(values['mean_utility_regret'])}"
            )
        if error is not None:
            lines.append(f"status=interrupted error={error}")
        return "\n".join(lines) + "\n"


@register_task
class XiangqiHistoryTask(_BaseXiangqiTask):
    family = "xiangqi-history"
    default_data_path = Path("data/xiangqi/history/tasks.jsonl")
    description = "Xiangqi multi-turn endgame checkmate tracking move history vs Pikafish (H2)."
    use_task_objects = True

    direct = False
    rules = False
    history = True
    multimodal = False
    external_engine = True

    def __init__(self) -> None:
        from minibench.datasets.xiangqi.history import HISTORY_SYSTEM_PROMPT

        self.system_prompt = HISTORY_SYSTEM_PROMPT
        super().__init__()

    def _selected_modes(self, evaluation_config: Mapping[str, Any]) -> tuple[str, ...]:
        mode = str(evaluation_config.get("history_mode", "move-history-only"))
        if mode == "paired":
            return ("full-state", "move-history-only")
        return (mode,)

    def requires_message_history(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return "move-history-only" in self._selected_modes(evaluation_config)

    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        modes = self._selected_modes(evaluation_config)
        return tuple((extract_task_id(t), m) for t in tasks for m in modes)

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
        from minibench.datasets.xiangqi.history import evaluate_history_tasks

        modes = self._selected_modes(evaluation_config)
        if not skip_keys:
            return evaluate_history_tasks(
                tasks,
                agent,
                on_result=on_result,
                history_mode=str(evaluation_config.get("history_mode", "move-history-only")),
                pikafish_path=evaluation_config.get("pikafish_path"),
                pikafish_binary_sha256=evaluation_config.get("pikafish_binary_sha256"),
                pikafish_nnue_sha256=evaluation_config.get("pikafish_nnue_sha256"),
                pikafish_depth=int(evaluation_config.get("pikafish_depth", 16)),
                pikafish_timeout=float(evaluation_config.get("pikafish_timeout", 60.0)),
            )
        collected: list[Any] = []
        for task in tasks:
            tid = extract_task_id(task)
            for mode in modes:
                if (tid, mode) in skip_keys:
                    continue
                collected.extend(
                    evaluate_history_tasks(
                        [task],
                        agent,
                        on_result=on_result,
                        history_mode=mode,
                        pikafish_path=evaluation_config.get("pikafish_path"),
                        pikafish_binary_sha256=evaluation_config.get("pikafish_binary_sha256"),
                        pikafish_nnue_sha256=evaluation_config.get("pikafish_nnue_sha256"),
                        pikafish_depth=int(evaluation_config.get("pikafish_depth", 16)),
                        pikafish_timeout=float(evaluation_config.get("pikafish_timeout", 60.0)),
                    )
                )
        return collected

    def result_key(self, result: Any) -> WorkKey:
        if isinstance(result, Mapping):
            return (str(result["task_id"]), str(result["history_mode"]))
        return (str(result.task_id), str(result.history_mode))

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        from minibench.datasets.xiangqi.history import HistoryResult

        return HistoryResult(**raw)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.xiangqi.history import summarize_history

        return summarize_history(results)

    def format_summary_text(
        self,
        summary: Mapping[str, Any],
        *,
        error: str | None = None,
    ) -> str:
        from minibench.datasets.xiangqi.runtime import display

        lines = [
            "Xiangqi History Evaluation",
            f"Total: {summary['total']} Missing: {summary['missing']}",
            f"Strict checkmate success: {display(summary['success_rate'], '.1%')}",
        ]
        for mode, values in summary.get("by_mode", {}).items():
            lines.append(
                f"{mode}: success={display(values['success_rate'], '.1%')} "
                f"missing={values['missing']}"
            )
        if error is not None:
            lines.append(f"status=interrupted error={error}")
        return "\n".join(lines) + "\n"


@register_task
class XiangqiMultimodalTask(_BaseXiangqiTask):
    family = "xiangqi-multimodal"
    default_data_path = Path("data/xiangqi/multimodal/tasks.jsonl")
    description = "Xiangqi paired text vs Chinese/Latin board-image mate-in-one (M2)."
    use_task_objects = False

    direct = False
    rules = False
    history = False
    multimodal = True
    external_engine = True

    def _selected_modes(self, evaluation_config: Mapping[str, Any]) -> tuple[str, ...]:
        modes = evaluation_config.get(
            "input_modes",
            ("text", "chinese-piece-image", "latin-piece-image"),
        )
        if isinstance(modes, str):
            modes = tuple(m.strip() for m in modes.split(",") if m.strip())
        return tuple(str(m) for m in modes)

    def requires_vision(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> bool:
        return any(mode != "text" for mode in self._selected_modes(evaluation_config))

    def plan_work_items(
        self,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
    ) -> tuple[WorkKey, ...]:
        modes = self._selected_modes(evaluation_config)
        return tuple((extract_task_id(t), m) for t in tasks for m in modes)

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
        from minibench.datasets.xiangqi.multimodal import evaluate_xiangqi_multimodal_tasks

        modes = self._selected_modes(evaluation_config)
        common_kwargs = {
            "pikafish_path": evaluation_config.get("pikafish_path"),
            "pikafish_binary_sha256": evaluation_config.get("pikafish_binary_sha256"),
            "pikafish_nnue_sha256": evaluation_config.get("pikafish_nnue_sha256"),
            "pikafish_depth": int(evaluation_config.get("pikafish_depth", 8)),
            "pikafish_timeout": float(evaluation_config.get("pikafish_timeout", 60.0)),
            "verify_with_pikafish": bool(evaluation_config.get("verify_with_pikafish", True)),
            "step_dir": evaluation_config.get("step_dir"),
        }
        if not skip_keys:
            return evaluate_xiangqi_multimodal_tasks(
                tasks,
                agent,
                on_result=on_result,
                modes=modes,
                **common_kwargs,
            )
        collected: list[Any] = []
        for task in tasks:
            tid = extract_task_id(task)
            pending_modes = tuple(m for m in modes if (tid, m) not in skip_keys)
            if not pending_modes:
                continue
            collected.extend(
                evaluate_xiangqi_multimodal_tasks(
                    [task],
                    agent,
                    on_result=on_result,
                    modes=pending_modes,
                    **common_kwargs,
                )
            )
        return collected

    def result_key(self, result: Any) -> WorkKey:
        if isinstance(result, Mapping):
            return (str(result["task_id"]), str(result["input_mode"]))
        return (str(result.task_id), str(result.input_mode))

    def deserialize_result(
        self,
        raw: dict[str, Any],
        *,
        tasks_by_id: Mapping[str, Any],
        evaluation_config: Mapping[str, Any],
    ) -> Any:
        return dict(raw)

    def summarize(
        self,
        results: list[Any],
        *,
        planned_total: int | None = None,
        run_status: str = "completed",
        error: str | None = None,
    ) -> dict[str, Any]:
        from minibench.datasets.xiangqi.multimodal import summarize_xiangqi_multimodal

        return summarize_xiangqi_multimodal(results)
