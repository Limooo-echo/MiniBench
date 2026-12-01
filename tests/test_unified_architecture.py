"""Tests for MiniBench's unified declarative architecture, layered configs, and CLI."""
from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import dataclass
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from minibench.cli import build_parser
from minibench.core.agent import Agent
from minibench.core.task import BenchmarkTask, WorkKey
from minibench.evaluate import run_experiment
from minibench.factory.config import (
    compose_experiment_config,
    list_config_presets,
    load_experiment_config,
    parse_eval_override,
)
from minibench.tasks import get_task, list_task_families, register_task, unregister_task


@dataclass(frozen=True)
class _DemoResult:
    task_id: str
    success: bool
    answer: str


class UnifiedArchitectureTests(unittest.TestCase):
    def test_custom_fifth_task_runs_and_resumes_without_core_changes(self):
        """A brand-new task only subclasses BenchmarkTask and registers via @register_task."""
        calls: list[str] = []
        fail_on_second = {"enabled": True}

        @register_task
        class DemoCountingTask(BenchmarkTask):
            family = "demo_counting"
            game = "demo"
            default_data_path = Path("unused.jsonl")
            system_prompt = "Count items."

            direct = True
            rules = False
            history = True
            multimodal = False
            resumable = True

            def load_tasks(self, path=None):
                return [
                    json.loads(line)
                    for line in Path(path).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]

            def evaluate(
                self,
                tasks,
                agent: Agent,
                evaluation_config,
                *,
                skip_keys=None,
                on_work_item_start=None,
                on_result=None,
            ):
                skip = skip_keys or set()
                results = []
                for task in tasks:
                    key: WorkKey = (task["id"], "single")
                    if key in skip:
                        continue
                    if on_work_item_start is not None:
                        on_work_item_start(key)
                    calls.append(task["id"])
                    if task["id"] == "demo-2" and fail_on_second["enabled"]:
                        raise RuntimeError("simulated transient crash")
                    raw = agent.generate(task["prompt"], task)
                    res = _DemoResult(
                        task_id=task["id"],
                        success=(raw.strip() == task["expected"]),
                        answer=raw.strip(),
                    )
                    results.append(res)
                    if on_result is not None:
                        on_result(res)
                return results

            def deserialize_result(self, raw, *, tasks_by_id, evaluation_config):
                return _DemoResult(**raw)

            def summarize(self, results, *, planned_total=None, run_status="completed", error=None):
                total = len(results)
                success = sum(int(r.success) for r in results)
                return {
                    "total": total,
                    "success": success,
                    "success_rate": success / total if total else 0.0,
                    "planned_total": planned_total,
                    "run_status": run_status,
                }

        self.addCleanup(unregister_task, "demo_counting")

        adapter = get_task("demo_counting")
        self.assertEqual(adapter.capabilities.dimensions, ("D", "H"))
        self.assertTrue(adapter.history)
        self.assertFalse(adapter.multimodal)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_path = root / "demo.jsonl"
            data_path.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "demo-1", "prompt": "1+1", "expected": "2"}),
                        json.dumps({"id": "demo-2", "prompt": "2+2", "expected": "4"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            preds_path = root / "preds.jsonl"
            preds_path.write_text(
                "\n".join(
                    [
                        json.dumps({"task_id": "demo-1", "raw_output": "2"}),
                        json.dumps({"task_id": "demo-2", "raw_output": "4"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            base_config = {
                "task": {"family": "demo_counting", "path": str(data_path)},
                "agent": {"name": "passthrough", "predictions": str(preds_path)},
                "provider": {"name": "generic"},
                "evaluation": {},
                "run": {
                    "output_dir": str(root / "runs"),
                    "run_name": "demo-resume-test",
                    "on_existing": "error",
                },
            }

            # First run fails on demo-2, durably checkpointing demo-1
            with self.assertRaisesRegex(RuntimeError, "simulated transient crash"):
                run_experiment(base_config)
            self.assertEqual(calls, ["demo-1", "demo-2"])

            run_dir = root / "runs" / "demo-resume-test"
            for artifact in (
                "manifest.json",
                "resolved_config.yaml",
                "run_state.json",
                "predictions.jsonl",
                "results.json",
                "summary.txt",
            ):
                self.assertTrue((run_dir / artifact).is_file(), artifact)
            state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "interrupted")
            self.assertEqual(state["completed_total"], 1)

            # Second run resumes and ONLY evaluates demo-2 (demo-1 is skipped!)
            fail_on_second["enabled"] = False
            calls.clear()
            resume_cfg = {**base_config, "run": {**base_config["run"], "on_existing": "resume"}}
            out = run_experiment(resume_cfg)
            self.assertEqual(calls, ["demo-2"])
            self.assertEqual(out["total"], 2)
            self.assertEqual(out["success"], 2)
            final_state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(final_state["status"], "completed")
            self.assertEqual(final_state["resume_count"], 1)

    def test_vision_capability_guard_blocks_text_only_provider_before_api_call(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = compose_experiment_config(
                task="one_stroke_multimodal",
                agent="direct",
                provider="deepseek",
                limit=1,
                output_dir=tmpdir,
            )
            with patch("minibench.experiments.runner.make_agent_from_config") as make_agent:
                with self.assertRaisesRegex(ValueError, "requires vision input"):
                    run_experiment(cfg)
                make_agent.assert_not_called()

    def test_all_layered_task_and_agent_presets_compose_cleanly(self):
        task_presets = list_config_presets("tasks")
        agent_presets = list_config_presets("agents")
        self.assertEqual(len(task_presets), 14)
        self.assertEqual(len(agent_presets), 9)
        for task_name in task_presets:
            with self.subTest(task=task_name):
                cfg = compose_experiment_config(task=task_name)
                self.assertIn(cfg["task"]["family"], list_task_families())
                limited = compose_experiment_config(task=task_name, agent="direct", limit=1)
                self.assertEqual(limited["agent"]["name"], "direct")

    def test_frozen_selection_supports_smoke_and_limit_overrides(self):
        formal = compose_experiment_config(task="xiangqi_rules")
        self.assertIn("formal/c2.jsonl", formal["task"]["selection"]["path"])

        smoke = compose_experiment_config(task="xiangqi_rules", smoke=True)
        self.assertIn("smoke/c2.jsonl", smoke["task"]["selection"]["path"])

        limited = compose_experiment_config(task="xiangqi_rules", limit=2)
        self.assertNotIn("selection", limited["task"])
        self.assertEqual(len(limited["task"]["task_ids"]), 2)

    def test_standalone_config_extends_and_eval_override_parsing(self):
        self.assertEqual(parse_eval_override("show_progress=false"), ("show_progress", False))
        self.assertEqual(parse_eval_override("oracle_depth=3"), ("oracle_depth", 3))
        self.assertEqual(parse_eval_override("input_modes=text,image"), ("input_modes", ["text", "image"]))

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parent = root / "base.yaml"
            parent.write_text(
                yaml.safe_dump(
                    {
                        "task": {"family": "zebra", "path": "data/zebra/tasks.jsonl"},
                        "agent": {"name": "direct"},
                        "provider": {"name": "deepseek"},
                        "run": {"output_dir": "runs"},
                    }
                ),
                encoding="utf-8",
            )
            child = root / "child.yaml"
            child.write_text(
                yaml.safe_dump({"extends": "base.yaml", "task": {"limit": 1}}),
                encoding="utf-8",
            )
            loaded = load_experiment_config(child)
            self.assertEqual(loaded["task"]["limit"], 1)
            self.assertEqual(loaded["provider"]["name"], "deepseek")

    def test_unified_cli_and_removal_of_legacy_commands(self):
        parser = build_parser()
        # Current unified commands parse cleanly
        for argv in (
            ["list"],
            ["list", "--json"],
            ["run", "--task", "zebra_direct", "--agent", "cot", "--provider", "deepseek", "--limit", "1", "--dry-run"],
            ["run-suite", "--tasks", "zebra_direct,one_stroke_direct", "--dry-run"],
            ["run-config", "experiment.yaml", "--limit", "1"],
            ["score-suite", "--manifest", "m.yaml", "--output", "out"],
            ["tools", "inspect-xiangqi", "--task", "xiangqi-history", "--id", "x"],
            ["tools", "build-xiangqi-gallery", "--output", "gallery.html"],
            ["tools", "render-mahjong-visual"],
        ):
            with self.subTest(argv=argv):
                args = parser.parse_args(argv)
                self.assertTrue(callable(args.func))

        # Legacy fragmented commands are cleanly removed
        for legacy in (
            ["evaluate-zebra"],
            ["evaluate-one-stroke"],
            ["evaluate-mahjong"],
            ["evaluate-mahjong-solo"],
            ["evaluate-mahjong-rules"],
            ["run-task", "xiangqi-mate-in-one"],
        ):
            with self.subTest(legacy=legacy), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    parser.parse_args(legacy)
                self.assertEqual(exc.exception.code, 2)

    def test_scripts_directory_contains_only_two_clean_sh_launchers(self):
        scripts_dir = Path("scripts")
        entries = sorted(p.name for p in scripts_dir.iterdir())
        self.assertEqual(entries, ["run_all.sh", "run_tasks.sh"])
        for name in entries:
            raw = (scripts_dir / name).read_bytes()
            self.assertNotIn(b"\r\n", raw, f"{name} must use LF line endings")


if __name__ == "__main__":
    unittest.main()
