import json
from pathlib import Path
import tempfile
import unittest

import yaml

from minibench.evaluate import run_config
from minibench.factory.config import (
    compose_experiment_config,
    list_config_presets,
    load_experiment_config,
    validate_experiment_config,
)
from minibench.experiments.registry import get_task_family_spec


class EvaluateConfigTests(unittest.TestCase):
    def test_visual_configs_use_qwen_3_8_max(self):
        visual_presets = (
            "mahjong_multimodal",
            "one_stroke_multimodal",
            "xiangqi_multimodal",
        )

        for preset in visual_presets:
            with self.subTest(preset=preset):
                config = compose_experiment_config(task=preset)
                self.assertEqual(config["provider"]["name"], "qwen")
                self.assertEqual(config["provider"]["model"], "qwen3.8-max")
                self.assertEqual(
                    config["provider"]["extra_body"],
                    {"enable_thinking": False},
                )

    def test_run_config_writes_run_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "runs"
            tasks_path = Path(tmpdir) / "zebra.jsonl"
            tasks_path.write_text(
                json.dumps(
                    {
                        "id": "zebra-unit",
                        "size": "2*2",
                        "puzzle": "Two houses and two attributes.",
                        "solution": {
                            "header": ["House", "Name", "Drink"],
                            "rows": [["1", "Alice", "tea"], ["2", "Bob", "milk"]],
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            predictions_path = Path(tmpdir) / "predictions.jsonl"
            predictions_path.write_text(
                json.dumps(
                    {
                        "task_id": "zebra-unit",
                        "raw_output": json.dumps(
                            {
                                "reasoning": "unit",
                                "solution": {
                                    "House 1": {"Name": "Alice", "Drink": "tea"},
                                    "House 2": {"Name": "Bob", "Drink": "milk"},
                                },
                            }
                        ),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            config_path = Path(tmpdir) / "experiment.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "task": {
                            "family": "zebra",
                            "path": str(tasks_path),
                            "limit": 1,
                            "task_ids": [],
                        },
                        "agent": {
                            "name": "passthrough",
                            "predictions": str(predictions_path),
                        },
                        "provider": {"name": "generic"},
                        "run": {
                            "output_dir": str(output_dir),
                            "run_name": "unit-run",
                        },
                    }
                ),
                encoding="utf-8",
            )

            result = run_config(config_path)

            run_dir = Path(result["run_dir"])
            self.assertEqual(result["total"], 1)
            self.assertEqual(result["success"], 1)
            self.assertTrue((run_dir / "predictions.jsonl").exists())
            self.assertTrue((run_dir / "results.json").exists())
            saved = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["puzzle_accuracy"], 1.0)
            self.assertIn("metrics", saved)
            self.assertEqual(saved["metrics"]["total"]["llm_calls"], 0)
            prediction = json.loads(
                (run_dir / "predictions.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            self.assertIn("metrics", prediction)
            self.assertIn("task_elapsed_seconds", prediction["metrics"])

    def test_run_config_passes_one_stroke_prompt_variant(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "runs"
            predictions_path = Path(tmpdir) / "predictions.jsonl"
            predictions_path.write_text(
                json.dumps(
                    {
                        "task_id": "os-path-001",
                        "raw_output": '{"path":["A","B","C","D"]}',
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            config_path = Path(tmpdir) / "experiment.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "task": {
                            "family": "one_stroke",
                            "path": "data/one_stroke/tasks.jsonl",
                            "limit": 1,
                            "task_ids": [],
                        },
                        "agent": {
                            "name": "passthrough",
                            "predictions": str(predictions_path),
                        },
                        "provider": {"name": "generic"},
                        "evaluation": {"prompt_variant": "euler_theorem"},
                        "run": {
                            "output_dir": str(output_dir),
                            "run_name": "one-stroke-unit-run",
                        },
                    }
                ),
                encoding="utf-8",
            )

            result = run_config(config_path)

            run_dir = Path(result["run_dir"])
            saved_prediction = json.loads(
                (run_dir / "predictions.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(result["success"], 1)
            self.assertEqual(saved_prediction["prompt_variant"], "euler_theorem")

    def test_one_stroke_rejects_removed_rule_and_image_modes(self):
        evaluations = (
            {"rule_mode": "full"},
            {"rule_modes": ["full"]},
            {"input_modes": ["clear_image"]},
            {"input_modes": ["challenge_image"]},
        )
        for evaluation in evaluations:
            with self.subTest(evaluation=evaluation):
                with self.assertRaises(ValueError):
                    validate_experiment_config(
                        {
                            "task": {"family": "one_stroke"},
                            "agent": {"name": "passthrough"},
                            "provider": {"name": "generic"},
                            "evaluation": evaluation,
                            "run": {"output_dir": "runs"},
                        }
                    )

    def test_run_config_expands_one_stroke_multimodal_input_modes(self):
        from minibench.datasets.one_stroke.dataset import load_one_stroke_tasks

        task = load_one_stroke_tasks("data/one_stroke/multimodal.jsonl")[0]
        raw_output = json.dumps(
            {
                "recognized_vertices": list(task.vertices),
                "recognized_edges": [list(edge) for edge in task.edges],
                "solvable": task.solution_exists,
                "path": list(task.solution_path),
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            predictions = Path(tmpdir) / "predictions.jsonl"
            predictions.write_text(
                json.dumps({"task_id": task.id, "raw_outputs": [raw_output] * 2})
                + "\n",
                encoding="utf-8",
            )
            config = Path(tmpdir) / "multimodal.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "task": {
                            "family": "one_stroke",
                            "path": "data/one_stroke/multimodal.jsonl",
                            "limit": 1,
                            "task_ids": [],
                        },
                        "agent": {
                            "name": "passthrough",
                            "predictions": str(predictions),
                        },
                        "provider": {"name": "generic"},
                        "evaluation": {
                            "input_modes": [
                                "text",
                                "image",
                            ]
                        },
                        "run": {
                            "output_dir": str(Path(tmpdir) / "runs"),
                            "run_name": "multimodal-unit-run",
                        },
                    }
                ),
                encoding="utf-8",
            )

            result = run_config(config)

        self.assertEqual(result["total"], 2)
        self.assertEqual(result["success"], 2)
        self.assertEqual(
            set(result["by_input_mode"]),
            {"text", "image"},
        )

    def test_one_stroke_presets_are_canonical_and_retry_safe(self):
        one_stroke_presets = [
            name for name in list_config_presets("tasks") if name.startswith("one_stroke_")
        ]
        self.assertEqual(
            one_stroke_presets,
            ["one_stroke_direct", "one_stroke_history", "one_stroke_multimodal"],
        )
        for preset in one_stroke_presets:
            with self.subTest(preset=preset):
                config = compose_experiment_config(task=preset)
                self.assertEqual(config["provider"]["max_retries"], 3)
                self.assertEqual(
                    config["provider"]["retry_initial_backoff_seconds"],
                    1.0,
                )
                self.assertEqual(
                    config["provider"]["retry_max_backoff_seconds"],
                    30.0,
                )

        canonical = compose_experiment_config(task="one_stroke_direct")
        self.assertEqual(canonical["provider"]["max_tokens"], 1024)
        self.assertEqual(canonical["run"]["on_existing"], "error")

        theorem = compose_experiment_config(
            task="one_stroke_direct",
            eval_overrides={"prompt_variant": "euler_theorem"},
        )
        self.assertEqual(theorem["task"], canonical["task"])
        self.assertEqual(theorem["agent"], canonical["agent"])
        self.assertEqual(theorem["provider"], canonical["provider"])
        self.assertEqual(theorem["evaluation"]["prompt_variant"], "euler_theorem")

    def test_invalid_task_family_reports_clear_error(self):
        with self.assertRaisesRegex(ValueError, "task.family must be one of"):
            validate_experiment_config(
                {
                    "task": {"family": "not-a-family"},
                    "agent": {"name": "passthrough"},
                    "provider": {"name": "generic"},
                    "run": {"output_dir": "runs"},
                }
            )

    def test_run_on_existing_defaults_to_error(self):
        config = validate_experiment_config(
            {
                "task": {"family": "zebra"},
                "agent": {"name": "passthrough"},
                "provider": {"name": "generic"},
                "run": {"output_dir": "runs"},
            }
        )

        self.assertEqual(config["run"]["on_existing"], "error")

    def test_resume_requires_safe_explicit_run_name(self):
        base = {
            "task": {"family": "zebra"},
            "agent": {"name": "passthrough"},
            "provider": {"name": "generic"},
        }
        with self.assertRaisesRegex(ValueError, "run.run_name is required"):
            validate_experiment_config({**base, "run": {"on_existing": "resume"}})
        for run_name in ("../escape", "nested/run", "nested\\run", ".", ".."):
            with self.subTest(run_name=run_name):
                with self.assertRaisesRegex(ValueError, "single directory name"):
                    validate_experiment_config(
                        {
                            **base,
                            "run": {
                                "on_existing": "resume",
                                "run_name": run_name,
                            },
                        }
                    )

    def test_provider_retry_fields_are_validated(self):
        base = {
            "task": {"family": "zebra"},
            "agent": {"name": "passthrough"},
            "run": {"output_dir": "runs"},
        }
        valid = validate_experiment_config(
            {
                **base,
                "provider": {
                    "name": "generic",
                    "max_retries": 3,
                    "retry_initial_backoff_seconds": 1.0,
                    "retry_max_backoff_seconds": 30.0,
                },
            }
        )
        self.assertEqual(valid["provider"]["max_retries"], 3)

        invalid_providers = (
            {"name": "generic", "max_retries": True},
            {"name": "generic", "max_retries": -1},
            {"name": "generic", "retry_initial_backoff_seconds": -0.1},
            {"name": "generic", "retry_max_backoff_seconds": float("inf")},
            {"name": "generic", "retry_max_backoff_seconds": 0},
            {"name": "generic", "retry_initial_backoff_seconds": 31},
            {
                "name": "generic",
                "retry_initial_backoff_seconds": 2.0,
                "retry_max_backoff_seconds": 1.0,
            },
        )
        for provider in invalid_providers:
            with self.subTest(provider=provider):
                with self.assertRaises(ValueError):
                    validate_experiment_config({**base, "provider": provider})

    def test_zebra_history_config_uses_structured_paired_modes(self):
        config = compose_experiment_config(task="zebra_history")

        self.assertEqual(config["provider"]["name"], "deepseek")
        self.assertEqual(config["run"]["on_existing"], "error")
        self.assertEqual(
            config["evaluation"]["memory_modes"],
            ["deferred_reasoning", "incremental_state", "incremental_state_pro"],
        )
        self.assertEqual(config["evaluation"]["state_max_tokens"], 2048)
        self.assertEqual(config["evaluation"]["state_validation_timeout_ms"], 10000)

    def test_missing_section_reports_clear_error(self):
        with self.assertRaisesRegex(ValueError, "missing required section: provider"):
            validate_experiment_config(
                {
                    "task": {"family": "one_stroke"},
                    "agent": {"name": "passthrough"},
                    "run": {"output_dir": "runs"},
                }
            )

    def test_task_family_specs_are_available(self):
        self.assertEqual(
            get_task_family_spec("zebra").default_path,
            Path("data/zebra/eval.jsonl"),
        )


if __name__ == "__main__":
    unittest.main()
