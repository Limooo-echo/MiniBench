import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from minibench.cli import build_parser
from minibench.datasets.mahjong.dataset import mahjong_task_from_dict
from minibench.datasets.mahjong_rule_variants.dataset import MahjongRuleVariantTask


class OfflineMahjongAgent:
    def generate(self, prompt, task):
        if task.family == "mahjong_rule_variants":
            return json.dumps({"action": "tsumo"})
        answer = {"winning_tiles": ["E"]}
        if task.task_id == "smoke-visual":
            answer.update(
                {
                    "hand": list(static_wait_task().hand),
                }
            )
        return json.dumps(answer)

    def generate_multimodal(self, prompt, task, *, images):
        return self.generate(prompt, task)

    def generate_messages(
        self,
        messages,
        task,
        *,
        temperature=None,
        max_tokens=None,
        json_mode=None,
    ):
        prompt = str(messages[-1]["content"]) if messages else ""
        return self.generate(prompt, task)


def static_wait_task():
    return mahjong_task_from_dict(
        {
            "id": "smoke-static",
            "goal": "winning_tiles",
            "hand": [
                "1m", "2m", "3m", "4m", "5m", "6m", "7p",
                "8p", "9p", "2s", "3s", "4s", "E",
            ],
            "tags": ["easy", "task:winning_tiles"],
        }
    )


def wildcard_rule_task():
    return MahjongRuleVariantTask(
        id="smoke-rule--red_dragon_wildcard",
        source_task_id="smoke-rule",
        channel="red_dragon_wildcard",
        seed=1,
        initial_hand=(
            "1m", "2m", "3m", "4p", "5p", "6p", "7s",
            "8s", "9s", "E", "E", "E", "N",
        ),
        wall=("N",),
        max_draws=1,
        round_wind="E",
        seat_wind="E",
        tags=("mahjong", "solo-draw-discard", "rule:red_dragon_wildcard"),
    )


class MahjongCliOfflineSmokeTests(unittest.TestCase):
    def test_unified_static_command_runs_offline(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "minibench.datasets.mahjong.dataset.load_mahjong_tasks",
            return_value=[static_wait_task()],
        ), patch(
            "minibench.experiments.runner.make_agent_from_config",
            return_value=OfflineMahjongAgent(),
        ):
            args = build_parser().parse_args(
                [
                    "run",
                    "--task",
                    "mahjong_direct",
                    "--output-dir",
                    tmpdir,
                    "--run-name",
                    "static-smoke",
                ]
            )
            self.assertEqual(args.func(args), 0)

    def test_unified_rule_and_history_commands_run_offline(self):
        for observation_mode in ("full-hand", "history-only"):
            with tempfile.TemporaryDirectory() as tmpdir, patch(
                "minibench.datasets.mahjong_rule_variants.dataset."
                "load_mahjong_rule_variant_tasks",
                return_value=[wildcard_rule_task()],
            ), patch(
                "minibench.experiments.runner.make_agent_from_config",
                return_value=OfflineMahjongAgent(),
            ):
                args = build_parser().parse_args(
                    [
                        "run",
                        "--task",
                        "mahjong_rules",
                        "--eval",
                        "rule_channels=red_dragon_wildcard",
                        "--eval",
                        f"observation_mode={observation_mode}",
                        "--output-dir",
                        tmpdir,
                        "--run-name",
                        f"{observation_mode}-smoke",
                    ]
                )
                self.assertEqual(args.func(args), 0)

    def test_unified_visual_command_runs_image_only_offline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "visual.png"
            image_path.write_bytes(b"offline-smoke")
            visual_task = mahjong_task_from_dict(
                {
                    "id": "smoke-visual",
                    "goal": "winning_tiles",
                    "hand": list(static_wait_task().hand),
                    "image": "visual.png",
                    "tags": [
                        "easy",
                        "task:winning_tiles",
                        "visual",
                    ],
                },
                source_path=Path(tmpdir) / "tasks.jsonl",
            )
            with patch(
                "minibench.datasets.mahjong.dataset.load_mahjong_tasks",
                return_value=[visual_task],
            ), patch(
                "minibench.experiments.runner.make_agent_from_config",
                return_value=OfflineMahjongAgent(),
            ):
                args = build_parser().parse_args(
                    [
                        "run",
                        "--task",
                        "mahjong_multimodal",
                        "--provider",
                        "qwen",
                        "--output-dir",
                        tmpdir,
                        "--run-name",
                        "visual-smoke",
                    ]
                )
                self.assertEqual(args.func(args), 0)

            results = json.loads(
                (Path(tmpdir) / "visual-smoke" / "results.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(results["planned_total"], 1)
            self.assertEqual(results["completed_total"], 1)


if __name__ == "__main__":
    unittest.main()
