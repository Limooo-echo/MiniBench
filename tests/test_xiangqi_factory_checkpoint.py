"""Offline durability and common-roster checks for the Xiangqi unified runner path."""
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from minibench.core.checkpoint import sha256_file
from minibench.experiments.runner import run_family_experiment
from minibench.tasks import get_task
from minibench.tasks.xiangqi import XiangqiHistoryTask, XiangqiMultimodalTask


@dataclass
class SavedResult:
    task_id: str
    success: bool | None = True
    input_mode: str = "text"
    status: str = "ok"


class XiangqiFactoryCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "tasks.jsonl"
        self.tasks = [{"id": "task-1"}, {"id": "task-2"}]
        self.data.write_text("".join(json.dumps(t) + "\n" for t in self.tasks), encoding="utf-8")
        self.run_config = {"output_dir": str(self.root), "run_name": "trial", "on_existing": "error"}
        self.config = {
            "task": {"family": "xiangqi-multimodal", "path": str(self.data)},
            "agent": {"name": "direct"},
            "provider": {"name": "qwen", "model": "fixture-vlm"},
            "evaluation": {
                "input_modes": ["chinese-piece-image", "latin-piece-image"],
                "verify_with_pikafish": False,
            },
            "run": self.run_config,
        }
        self.run_dir = self.root / "trial"

    def _run_with_adapter(self, evaluator, *, tasks=None, input_modes=None):
        selected_tasks = tasks if tasks is not None else [self.tasks[0]]
        cfg = {
            **self.config,
            "evaluation": {
                **self.config["evaluation"],
                "input_modes": input_modes or ["chinese-piece-image", "latin-piece-image"],
            },
        }
        adapter = XiangqiMultimodalTask()

        def prepare_run_dir(run_dir, *, tasks, config, data_path):
            (run_dir / "selected_tasks.jsonl").write_text(self.data.read_text(encoding="utf-8"), encoding="utf-8")
            (run_dir / "run_metadata.json").write_text("{}\n", encoding="utf-8")

        def create_agent(*args, **kwargs):
            for name in ("selected_tasks.jsonl", "resolved_config.yaml", "run_metadata.json", "run_state.json"):
                self.assertTrue((self.run_dir / name).is_file(), name)
            return Mock()

        with patch.object(adapter, "load_tasks", return_value=selected_tasks), \
             patch.object(adapter, "prepare_run_dir", side_effect=prepare_run_dir), \
             patch.object(adapter, "evaluate", side_effect=evaluator), \
             patch.object(adapter, "summarize", side_effect=lambda results, **kw: {"total": len(results)}), \
             patch.object(adapter, "format_summary_text", return_value="finished\n"), \
             patch("minibench.experiments.runner.get_task", return_value=adapter), \
             patch("minibench.experiments.runner.make_agent_from_config", side_effect=create_agent):
            return run_family_experiment(cfg)

    def test_interruption_preserves_completed_mode_and_frozen_inputs(self):
        def evaluator(tasks, agent, eval_cfg, *, skip_keys=None, on_work_item_start=None, on_result=None):
            on_result(SavedResult("task-1", input_mode="chinese-piece-image"))
            saved = (self.run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(saved), 1)
            self.assertEqual(json.loads(saved[0])["task_id"], "task-1")
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self._run_with_adapter(evaluator)
        state = json.loads((self.run_dir / "run_state.json").read_text(encoding="utf-8"))
        self.assertEqual((state["status"], state["completed_total"]), ("interrupted", 1))
        before = (self.run_dir / "predictions.jsonl").read_bytes()
        with self.assertRaises(FileExistsError):
            self._run_with_adapter(evaluator)
        self.assertEqual((self.run_dir / "predictions.jsonl").read_bytes(), before)

    def test_all_modes_are_durable_and_completed(self):
        results = [
            SavedResult("task-1", input_mode="chinese-piece-image"),
            SavedResult("task-1", input_mode="latin-piece-image"),
        ]

        def evaluator(tasks, agent, eval_cfg, *, skip_keys=None, on_work_item_start=None, on_result=None):
            for item in results:
                on_result(item)
            return results

        directory, summary = self._run_with_adapter(evaluator)
        saved = [
            json.loads(line)
            for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([r["input_mode"] for r in saved], [r.input_mode for r in results])
        self.assertEqual(summary["total"], 2)
        state = json.loads((directory / "run_state.json").read_text(encoding="utf-8"))
        self.assertEqual((state["status"], state["completed_total"]), ("completed", 2))

    def test_runtime_exception_preserves_previous_result(self):
        def evaluator(tasks, agent, eval_cfg, *, skip_keys=None, on_work_item_start=None, on_result=None):
            on_result(SavedResult("task-1", input_mode="chinese-piece-image"))
            raise RuntimeError("fixture engine disconnected")

        with self.assertRaisesRegex(RuntimeError, "engine disconnected"):
            self._run_with_adapter(evaluator)
        state = json.loads((self.run_dir / "run_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "interrupted")
        self.assertEqual(state["completed_total"], 1)
        self.assertEqual(
            len((self.run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()),
            1,
        )

    def test_callback_is_forwarded_to_each_xiangqi_adapter(self):
        callback = Mock()
        targets = {
            "xiangqi-mate-in-one": "minibench.datasets.xiangqi.mate_in_one.evaluate_mate_in_one_tasks",
            "xiangqi-history": "minibench.datasets.xiangqi.history.evaluate_history_tasks",
            "xiangqi-rule-variants": "minibench.datasets.xiangqi.rule_variants.evaluate_rule_variant_tasks",
            "xiangqi-multimodal": "minibench.datasets.xiangqi.multimodal.evaluate_xiangqi_multimodal_tasks",
        }
        for family, target in targets.items():
            with self.subTest(family=family), patch(target, return_value=[]) as mocked:
                adapter = get_task(family)
                adapter.evaluate([{"id": "t1"}], Mock(), {}, on_result=callback)
                self.assertIs(mocked.call_args.kwargs["on_result"], callback)

    def test_frozen_roster_preserves_order_and_rejects_resampling_or_changed_gold(self):
        roster = self.root / "selected.jsonl"
        roster.write_text(json.dumps(self.tasks[1]) + "\n", encoding="utf-8")
        config = {"selection": {"path": str(roster), "sha256": sha256_file(roster)}}
        adapter = XiangqiHistoryTask()

        def load_records(path, **kwargs):
            return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]

        with patch("minibench.datasets.xiangqi.schema.load_records", load_records):
            chosen = adapter.select_tasks(self.tasks, config, {}, self.data)
            self.assertEqual(chosen, [self.tasks[1]])
            for extra in ({"sampling": {"enabled": True}}, {"limit": 1}, {"task_ids": ["task-2"]}):
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    adapter.select_tasks(self.tasks, {**config, **extra}, {}, self.data)
            roster.write_text(json.dumps({"id": "task-2", "gold": "modified"}) + "\n", encoding="utf-8")
            config["selection"]["sha256"] = sha256_file(roster)
            with self.assertRaisesRegex(ValueError, "differs from the source dataset"):
                adapter.select_tasks(self.tasks, config, {}, self.data)


if __name__ == "__main__":
    unittest.main()
