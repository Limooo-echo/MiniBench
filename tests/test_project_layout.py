"""Current module boundaries, CLI ownership, layered presets, and fingerprint coverage."""
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

from minibench.cli import build_parser
from minibench.core import checkpoint
from minibench.experiments.registry import TASK_FAMILIES, get_task_family_spec, list_task_families
from minibench.factory.config import compose_experiment_config, list_config_presets


class ProjectLayoutTests(unittest.TestCase):
    def test_registry_keeps_all_current_task_families(self):
        self.assertEqual(
            set(list_task_families()),
            {
                "one_stroke",
                "zebra",
                "mahjong",
                "mahjong_solo",
                "mahjong_rule_variants",
                "xiangqi-mate-in-one",
                "xiangqi-rule-variants",
                "xiangqi-history",
                "xiangqi-multimodal",
            },
        )
        for family in list(TASK_FAMILIES):
            with self.subTest(family=family):
                spec = get_task_family_spec(family)
                self.assertTrue(spec.default_path.is_file())
                for method in (
                    spec.load_tasks,
                    spec.evaluate,
                    spec.summarize,
                    spec.plan_work_items,
                ):
                    self.assertTrue(callable(method))

    def test_cli_handlers_are_owned_by_their_command_groups(self):
        parser = build_parser()
        cases = {
            "list": ([], "run"),
            "run": (["--task", "zebra_direct"], "run"),
            "run-config": (["experiment.yaml"], "run"),
            "run-suite": (["--tasks", "zebra_direct"], "run"),
            "score-suite": (["--manifest", "manifest.yaml", "--output", "report"], "scoring"),
            "tools": (["inspect-xiangqi", "--task", "xiangqi-history", "--id", "test"], "tools"),
        }
        for command, (arguments, owner) in cases.items():
            with self.subTest(command=command):
                args = parser.parse_args([command, *arguments])
                self.assertEqual(args.func.__module__, f"minibench.commands.{owner}")

    def test_all_shipped_task_presets_compose_with_current_agents(self):
        presets = list_config_presets("tasks")
        self.assertEqual(len(presets), 14)
        for preset in presets:
            with self.subTest(preset=preset):
                config = compose_experiment_config(task=preset)
                self.assertNotEqual(config["agent"]["name"], "openai-compatible")

    def test_old_orchestration_modules_are_removed(self):
        for obsolete in (
            "minibench.factory.experiments",
            "minibench.experiments.dispatch",
            "minibench.core.one_stroke_checkpoint",
        ):
            with self.subTest(module=obsolete):
                self.assertIsNone(find_spec(obsolete))

    def test_resume_fingerprint_covers_core_and_task_orchestration_files(self):
        package_root = Path(checkpoint.__file__).resolve().parents[1]
        watched = [
            package_root / "core" / "task.py",
            package_root / "core" / "checkpoint.py",
            package_root / "experiments" / "runner.py",
            package_root / "tasks" / "zebra.py",
            package_root / "tasks" / "one_stroke.py",
            package_root / "tasks" / "xiangqi.py",
            package_root / "tasks" / "mahjong.py",
        ]
        for target in watched:
            with self.subTest(file=target.name):
                def original(path):
                    return Path(path).as_posix()

                def changed(path):
                    p = Path(path).resolve()
                    suffix = ":changed" if p == target.resolve() else ""
                    return p.as_posix() + suffix

                with patch.object(checkpoint, "sha256_file", side_effect=original):
                    before = checkpoint.build_code_fingerprint()
                with patch.object(checkpoint, "sha256_file", side_effect=changed):
                    after = checkpoint.build_code_fingerprint()
                self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
