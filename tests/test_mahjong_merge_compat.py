"""Public-entrypoint regressions for the Mahjong/runtime merge boundary."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from minibench.agents import (
    CoTAgent, CriticRefineAgent, DirectAgent, PlanThenSolveAgent, TreeOfThoughtAgent,
)
from minibench.core.agent import ReasoningConfig
from minibench.datasets.mahjong_rule_variants.evaluation import (
    evaluate_mahjong_rule_variant_task, summarize_mahjong_rule_variants,
)
from minibench.datasets.mahjong_rule_variants.rules import RED_DRAGON_WILDCARD
from minibench.datasets.mahjong_solo.evaluation import (
    evaluate_mahjong_solo_task, summarize_mahjong_solo,
)
from minibench.factory.config import compose_experiment_config, list_config_presets
from minibench.experiments.runner import run_family_experiment
from minibench.scoring.adapters import score_record
from tools.data.summarize_mahjong_solo_traces import summarize_run
from tests.test_mahjong_rule_variants import make_task
from tests.test_mahjong_solo import delayed_tsumo_task, tsumo_task
from tests.test_reasoning_agents import FakeClient


class FailingClient(FakeClient):
    def _next(self):
        value = super()._next()
        if isinstance(value, Exception):
            raise value
        return value


class MahjongMergeCompatibilityTests(unittest.TestCase):
    def families(self, task):
        variant = make_task(RED_DRAGON_WILDCARD, task.initial_hand,
                            task.wall[:task.max_draws])
        return (
            (task, evaluate_mahjong_solo_task, summarize_mahjong_solo),
            (variant, evaluate_mahjong_rule_variant_task, summarize_mahjong_rule_variants),
        )

    def test_all_current_mahjong_configs_validate_after_strict_agent_merge(self):
        presets = [p for p in list_config_presets("tasks") if p.startswith("mahjong_")]
        self.assertEqual(len(presets), 4)
        for preset in presets:
            with self.subTest(preset=preset):
                config = compose_experiment_config(task=preset)
                self.assertEqual(config["agent"]["prompt_version"], "v2")
                self.assertNotIn("samples", config["agent"])

    def test_extracted_runner_runs_solo_and_selected_rule_channels(self):
        channels = [RED_DRAGON_WILDCARD,
                    "red_dragon_wildcard+cyclic_one_tile_substitution"]
        for family in ("mahjong_solo", "mahjong_rule_variants"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = tsumo_task()
                path = root / "tasks.jsonl"
                path.write_text(json.dumps(asdict(source)) + "\n", encoding="utf-8")
                evaluation = {"observation_mode": "history-only"}
                if family == "mahjong_rule_variants":
                    evaluation["rule_channels"] = channels
                config = {
                    "task": {"family": family, "path": str(path), "limit": 1},
                    "agent": {"name": "cot"},
                    "provider": {"name": "deepseek"},
                    "evaluation": evaluation,
                    "run": {"output_dir": str(root), "run_name": "runner-merge"},
                }
                agent = CoTAgent(FakeClient(["complete hand", '{"action":"tsumo"}'] * 6),
                                 ReasoningConfig(prompt_version="v2"))
                with patch("minibench.experiments.runner.make_agent_from_config",
                           return_value=agent):
                    run_dir, summary = run_family_experiment(config)
                expected_total = len(channels) if family == "mahjong_rule_variants" else 1
                self.assertEqual(summary["total"], expected_total)
                self.assertEqual(summary["planned_total"], expected_total)
                self.assertEqual(summary["run_status"], "completed")
                records = [json.loads(line) for line in
                           (run_dir / "predictions.jsonl").read_text(
                               encoding="utf-8").splitlines()]
                self.assertEqual(len(records), expected_total)
                self.assertTrue(all(record["observation_mode"] == "history-only"
                                    for record in records))
                if family == "mahjong_rule_variants":
                    self.assertEqual({record["channel"] for record in records}, set(channels))

    def test_all_architectures_keep_stage_outputs_in_both_evaluation_entrypoints(self):
        final = '{"action":"tsumo"}'
        proposal = json.dumps({"thought": "four melds and a pair", "state_summary": "win",
                               "terminal": True, "proposed_answer": {"action": "tsumo"}})
        evaluation = json.dumps({"evaluations": [{"node_id": "n0001", "score": 1,
                                 "valid": True, "terminal": True, "reason": "complete"}]})
        plan = json.dumps({"steps": ["inspect melds", "declare tsumo"],
                           "checks": ["four melds and a pair"]})
        critique = json.dumps({"is_valid": True, "issues": [], "corrections": []})
        cases = (
            (DirectAgent, [final]),
            (CoTAgent, ["complete hand", final]),
            (PlanThenSolveAgent, [plan, final, final]),
            (CriticRefineAgent, [final, critique, final]),
            (TreeOfThoughtAgent, [proposal, evaluation, final]),
        )
        for task, evaluate, _ in self.families(tsumo_task()):
            for mode in ("full-hand", "history-only"):
                for agent_type, responses in cases:
                    with self.subTest(task=task.id, mode=mode, agent=agent_type.name):
                        config = ReasoningConfig(prompt_version="v2", max_depth=1,
                                                 branching_factor=1, beam_width=1)
                        client = FakeClient(responses)
                        agent = agent_type(client, config)
                        result = evaluate(task, agent, observation_mode=mode)
                        self.assertTrue(result.success)
                        self.assertEqual(result.metrics["llm_calls"], len(responses))
                        self.assertEqual(result.process_score, 1)
                        self.assertEqual(len(result.reasoning_traces), 1)
                        self.assertEqual([stage["output"] for stage in
                                          result.reasoning_traces[0]["stages"]], responses)
                        self.assertEqual(result.reasoning_traces[0]["metadata"]["prompt_version"], "v2")
                        self.assertEqual(agent.config, config)
                        self.assertEqual(agent.runtime.trace_mode, "summary")
                        self.assertIsNone(agent.runtime.active_span_id)

    def test_invalid_final_is_an_action_retry_not_api_error_or_hidden_format_repair(self):
        for task, evaluate, summarize in self.families(tsumo_task()):
            for mode in ("full-hand", "history-only"):
                with self.subTest(task=task.id, mode=mode):
                    client = FakeClient(["complete", "not JSON", "complete", '{"action":"tsumo"}'])
                    agent = CoTAgent(client, ReasoningConfig(prompt_version="v2"))
                    result = evaluate(task, agent, observation_mode=mode)
                    summary = summarize([result])
                    self.assertTrue(result.success)
                    self.assertEqual(result.first_attempt_outputs, ["not JSON"])
                    self.assertEqual(result.evaluation_status, "completed")
                    self.assertEqual(summary["api_error_total"], 0)
                    self.assertEqual(summary["strict_first_attempt_success"], 0)
                    self.assertEqual(summary["retry_corrected_success"], 1)
                    self.assertEqual((result.correct_steps, result.total_steps), (1, 2))
                    self.assertEqual(result.process_score, .5)
                    self.assertEqual(len(client.calls), 4)
                    self.assertFalse(any(stage["is_format_repair"] for trace in
                                         result.reasoning_traces for stage in trace["stages"]))
                    if mode == "history-only":
                        self.assertEqual(result.conversation[1]["content"], "{}")

    def test_api_error_excludes_the_whole_episode_from_both_process_scores(self):
        for task, evaluate, summarize in self.families(delayed_tsumo_task()):
            for mode in ("full-hand", "history-only"):
                with self.subTest(task=task.id, mode=mode):
                    client = FailingClient(["discard 9s", '{"action":"discard","tile":"9s"}',
                                            RuntimeError("simulated transport timeout")])
                    agent = CoTAgent(client, ReasoningConfig(prompt_version="v2"))
                    result = evaluate(task, agent, observation_mode=mode)
                    summary = summarize([result])
                    self.assertIsNone(result.success)
                    self.assertIsNone(result.score)
                    self.assertIsNone(result.process_score)
                    self.assertIsNone(summary["average_process_score"])
                    self.assertIsNone(summary["shanten_optimal_discard_rate"])
                    self.assertEqual(summary["api_error_total"], 1)
                    self.assertEqual(summary["evaluated_total"], 0)
                    self.assertEqual(result.metrics["llm_calls"], 3)
                    offline = score_record("mahjong_solo", "H", asdict(result),
                                           asdict(task), mode="history-only")
                    self.assertIsNone(offline["y"])
                    self.assertIsNone(offline["p"])
                    self.assertIsNone(agent.runtime.active_span_id)

    def test_trace_summary_uses_current_runtime_stages_including_tot(self):
        record = {
            "success": True,
            "agent_actions": [{"action": "tsumo"}],
            "reasoning_traces": [{
                "architecture": "tot",
                "stages": [
                    {"stage_name": "tot.propose.depth1.n0001", "output": "candidate",
                     "token_usage": {"completion_tokens": 12}},
                    {"stage_name": "tot.evaluate.depth1", "output": "evaluation",
                     "token_usage": {"completion_tokens": 8}},
                    {"stage_name": "tot.final", "output": '{"action":"tsumo"}',
                     "token_usage": {"completion_tokens": 6}},
                ],
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "predictions.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            summary = summarize_run(root)
        self.assertEqual(set(summary["stages"]),
                         {"tot.propose.depth1.n0001", "tot.evaluate.depth1", "tot.final"})
        self.assertEqual(sum(stage["completion_tokens"] for stage in
                             summary["stages"].values()), 26)
        self.assertEqual(summary["saved_reasoning_traces"], 1)

    def test_v2_cot_history_keeps_current_turn_and_prior_conversation(self):
        client = FakeClient(["discard 9s", '{"action":"discard","tile":"9s"}',
                             "complete hand", '{"action":"tsumo"}'])
        result = evaluate_mahjong_solo_task(delayed_tsumo_task(),
            CoTAgent(client, ReasoningConfig(prompt_version="v2")), observation_mode="history-only")
        self.assertTrue(result.success)
        self.assertEqual(len(client.calls), 4)
        for call in client.calls[2:]:
            messages = call["messages"]
            self.assertEqual([message["role"] for message in messages],
                             ["user", "assistant", "user"])
            self.assertEqual(messages[:-1], result.conversation[:2])
            wrapped = messages[-1]["content"]
            task_input = json.loads(wrapped.split("<INPUT>\n", 1)[1].split("\n</INPUT>", 1)[0])
            self.assertEqual(task_input["task_prompt"], result.conversation[2]["content"])
            self.assertNotIn("Current hand", task_input["task_prompt"])
        final_prompt = client.calls[3]["messages"][-1]["content"]
        prior_state = json.loads(final_prompt.split("<PRIOR_STATE>\n", 1)[1].split("\n</PRIOR_STATE>", 1)[0])
        self.assertEqual(prior_state, {"reasoning_or_draft": "complete hand"})

    def test_offline_scorer_cannot_overwrite_strict_winning_tile_failures(self):
        task = {"id": "strict", "goal": "winning_tiles", "hand": list(tsumo_task().initial_hand)}
        for payload in ({"winning_tiles": ["E", "E"]},
                        {"winning_tiles": ["E", 3]},
                        {"winning_tiles": ["E"], "notes": "memory"}):
            with self.subTest(payload=payload):
                scored = score_record("mahjong", "D", {"raw_output": json.dumps(payload)}, task, mode="text")
                self.assertEqual(scored["y"], 0)


if __name__ == "__main__":
    unittest.main()
