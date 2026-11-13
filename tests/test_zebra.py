import json
from pathlib import Path
import tempfile
import unittest

from minibench.datasets.zebra.dataset import (
    difficulty_for_size,
    load_zebra_tasks,
    zebra_task_from_dict,
)
from minibench.datasets.zebra.evaluation import (
    evaluate_zebra_tasks,
    extract_last_complete_json,
    plan_zebra_work_items,
    score_zebra_output,
    summarize_zebra,
    zebra_result_key,
    zebra_work_key,
)
from minibench.datasets.zebra.prompting import build_zebra_prompt
from minibench.datasets.zebra.state_validation import initial_candidate_state


def task_record(**overrides):
    record = {
        "id": "zebra-unit",
        "size": "2*2",
        "puzzle": (
            "There are 2 houses, numbered 1 to 2 from left to right, as seen from across the street. "
            "Each house is occupied by a different person. Each house has a unique attribute for each of the following characteristics:\n"
            " - Each person has a unique name: `Alice`, `Bob`\n"
            " - Each person has a unique favorite drink: `tea`, `milk`"
        ),
        "solution": {
            "header": ["House", "Name", "Drink"],
            "rows": [["1", "Alice", "tea"], ["2", "Bob", "milk"]],
        },
        "capability": "direct",
        "rule_context": None,
        "clue_turns": [],
        "tags": ["source:fixture"],
    }
    record.update(overrides)
    return record


def correct_output():
    return json.dumps(
        {
            "reasoning": "Solved.",
            "solution": {
                "House 1": {"Name": " alice ", "Drink": "TEA"},
                "House 2": {"Name": "BOB", "Drink": "milk"},
            },
        }
    )


class RecordingMessageAgent:
    def __init__(self):
        self.calls = []

    def generate_messages(
        self,
        messages,
        task,
        *,
        temperature=None,
        max_tokens=None,
        json_mode=None,
    ):
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        if "Now solve the puzzle" in messages[-1]["content"]:
            return correct_output()
        if "complete structured candidate state" in messages[0]["content"]:
            return json.dumps(initial_candidate_state(task))
        turn = sum(message["role"] == "user" for message in messages)
        return json.dumps({"acknowledged": turn})


class PhaseAwareRecordingAgent:
    def __init__(self):
        self.calls = []
        self.legacy_calls = 0

    def generate_messages_for_phase(
        self,
        messages,
        task,
        *,
        phase,
        temperature=None,
        max_tokens=None,
        json_mode=None,
    ):
        self.calls.append(
            {
                "phase": phase,
                "messages": [dict(message) for message in messages],
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        if phase == "final":
            return correct_output()
        return json.dumps(initial_candidate_state(task))

    def generate_messages(self, messages, task, **kwargs):
        self.legacy_calls += 1
        raise AssertionError("legacy dispatcher should not be selected")


class ZebraTests(unittest.TestCase):
    def test_builtin_smoke_set_covers_three_difficulties(self):
        tasks = load_zebra_tasks()

        self.assertEqual(len(tasks), 3)
        self.assertEqual(
            {(task.size, task.difficulty) for task in tasks},
            {("2*2", "easy"), ("4*4", "medium"), ("5*6", "hard")},
        )
        self.assertTrue(all("source:WildEval/ZebraLogic" in task.tags for task in tasks))

    def test_formal_evaluation_set_has_one_hundred_balanced_tasks(self):
        eval_path = Path(__file__).resolve().parents[1] / "data" / "zebra" / "eval.jsonl"
        tasks = load_zebra_tasks(eval_path)

        self.assertEqual(len(tasks), 100)
        self.assertEqual(
            {
                difficulty: sum(task.difficulty == difficulty for task in tasks)
                for difficulty in ("easy", "medium", "hard")
            },
            {"easy": 34, "medium": 33, "hard": 33},
        )
        self.assertTrue(all("benchmark:eval" in task.tags for task in tasks))

    def test_loader_accepts_zeroeval_shape_and_derives_difficulty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tasks.jsonl"
            path.write_text(json.dumps(task_record()) + "\n", encoding="utf-8")

            task = load_zebra_tasks(path)[0]

        self.assertEqual(task.solution.header, ("House", "Name", "Drink"))
        self.assertEqual(task.difficulty, "easy")
        self.assertEqual(task.source_id, "zebra-unit")
        self.assertEqual(task.variant, "direct")
        self.assertIn("difficulty:easy", task.tags)

    def test_size_mapping_uses_zeroeval_buckets(self):
        self.assertEqual(difficulty_for_size("4*2"), "easy")
        self.assertEqual(difficulty_for_size("4*4"), "medium")
        self.assertEqual(difficulty_for_size("4*5"), "hard")
        self.assertEqual(difficulty_for_size("6*6"), "hard")

    def test_prompt_contains_example_rule_context_and_dynamic_grid(self):
        task = zebra_task_from_dict(task_record(rule_context="Names cannot repeat."))

        prompt = build_zebra_prompt(task)

        self.assertIn("# Example Puzzle", prompt)
        self.assertIn("Names cannot repeat.", prompt)
        self.assertIn('"House 2"', prompt)
        self.assertIn('"Drink": "___"', prompt)

    def test_extracts_last_complete_json(self):
        output = 'draft {"solution":null}\nfinal ' + correct_output()

        parsed = extract_last_complete_json(output)

        self.assertEqual(parsed["reasoning"], "Solved.")

    def test_scores_json_with_braces_and_escaped_quotes_in_reasoning(self):
        task = zebra_task_from_dict(task_record())
        for reasoning in (
            "An opening brace { is just text.",
            "A closing brace } is just text.",
            'Quoted \\" text, a backslash \\ and an opening brace {.',
            'A draft object {"solution":null} is just quoted evidence.',
        ):
            with self.subTest(reasoning=reasoning):
                payload = json.loads(correct_output())
                payload["reasoning"] = reasoning
                output = '"Quoted prose" before JSON:\n' + json.dumps(payload, indent=2)
                parsed = extract_last_complete_json(output)
                self.assertEqual(parsed, payload)
                self.assertTrue(score_zebra_output(task, output)["success"])

    def test_does_not_repair_invalid_raw_newline_inside_json_string(self):
        output = correct_output().replace("Solved.", "First line\nsecond line")
        self.assertIsNone(extract_last_complete_json(output))
        self.assertTrue(score_zebra_output(zebra_task_from_dict(task_record()), output)["no_answer"])

    def test_last_complete_object_policy_is_preserved(self):
        self.assertEqual(
            extract_last_complete_json(correct_output() + '\n{"draft":'),
            json.loads(correct_output()),
        )
        self.assertIsNone(extract_last_complete_json(correct_output() + '\n{"draft":}'))

    def test_scores_complete_grid_with_case_and_whitespace_normalization(self):
        score = score_zebra_output(zebra_task_from_dict(task_record()), correct_output())

        self.assertTrue(score["success"])
        self.assertEqual(score["correct_cells"], 4)
        self.assertEqual(score["cell_accuracy"], 1.0)
        self.assertFalse(score["no_answer"])

    def test_missing_cell_is_partial_but_not_no_answer(self):
        output = json.dumps(
            {
                "reasoning": "partial",
                "solution": {
                    "House 1": {"Name": "Alice", "Drink": "tea"},
                    "House 2": {"Name": "Bob"},
                },
            }
        )

        score = score_zebra_output(zebra_task_from_dict(task_record()), output)

        self.assertFalse(score["success"])
        self.assertEqual(score["correct_cells"], 3)
        self.assertEqual(score["cell_accuracy"], 0.75)
        self.assertFalse(score["no_answer"])

    def test_illegal_json_counts_as_no_answer(self):
        score = score_zebra_output(zebra_task_from_dict(task_record()), "not json")

        self.assertFalse(score["parsed"])
        self.assertTrue(score["no_answer"])
        self.assertEqual(score["cell_accuracy"], 0.0)
        self.assertIsNone(score["is_legal"])

    def test_legality_detects_multiple_assignments_without_taking_first_answer(self):
        output = json.loads(correct_output())
        output["solution"]["House 1"]["Name"] = ["Alice", "Bob"]
        score = score_zebra_output(zebra_task_from_dict(task_record()), json.dumps(output))
        self.assertFalse(score["is_legal"])
        self.assertFalse(score["success"])
        self.assertEqual(score["correct_cells"], 3)

    def test_legality_detects_repeated_value_in_same_attribute(self):
        output = json.loads(correct_output())
        output["solution"]["House 2"]["Name"] = "ALICE"
        score = score_zebra_output(zebra_task_from_dict(task_record()), json.dumps(output))
        self.assertFalse(score["is_legal"])
        self.assertIn("repeated_value:Name/alice:House 1,House 2", score["legality_reasons"])

    def test_wrong_permutation_or_missing_cells_are_not_uniqueness_violations(self):
        output = {"solution": {
            "House 1": {"Name": "Bob", "Drink": "milk"},
            "House 2": {"Name": "Alice"},
        }}
        score = score_zebra_output(zebra_task_from_dict(task_record()), json.dumps(output))
        self.assertFalse(score["success"])
        self.assertTrue(score["is_legal"])

    def test_history_protocols_use_real_role_history_and_equal_rounds(self):
        task = zebra_task_from_dict(
            task_record(
                capability="history_memory",
                clue_turns=["Alice is in the first house.", "The person who likes milk is in the second house."],
            )
        )
        agent = RecordingMessageAgent()

        results = evaluate_zebra_tasks(
            [task], agent, memory_modes=("incremental_state", "deferred_reasoning"),
        )

        self.assertEqual(len(results), 2)
        self.assertTrue(all(result.success for result in results))
        self.assertEqual([result.memory_mode for result in results], [
            "incremental_state",
            "deferred_reasoning",
        ])
        self.assertEqual(len(agent.calls), 6)
        self.assertEqual(
            [message["role"] for message in results[0].conversation],
            ["system", "user", "assistant"],
        )
        self.assertEqual(
            [message["role"] for message in results[1].conversation],
            ["system", "user", "assistant", "user", "assistant", "user", "assistant"],
        )
        second_incremental_call = agent.calls[1]["messages"]
        self.assertEqual(len(second_incremental_call), 2)
        self.assertIn('"domains"', second_incremental_call[1]["content"])
        self.assertIn(task.clue_turns[0], second_incremental_call[1]["content"])
        second_deferred_call = agent.calls[4]["messages"]
        self.assertEqual(second_deferred_call[2]["role"], "assistant")
        self.assertIn("acknowledged", second_deferred_call[2]["content"])

        summary = summarize_zebra(results)
        self.assertEqual(summary["by_memory_mode"]["incremental_state"]["success"], 1)
        self.assertEqual(summary["by_memory_mode"]["deferred_reasoning"]["success"], 1)

    def test_phase_aware_dispatcher_is_preferred_and_uses_public_phases(self):
        task = zebra_task_from_dict(
            task_record(
                capability="history_memory",
                clue_turns=["Alice is in the first house.", "The person who likes milk is in the second house."],
            )
        )
        agent = PhaseAwareRecordingAgent()

        results = evaluate_zebra_tasks(
            [task],
            agent,
            memory_modes=("incremental_state",),
            state_max_tokens=7,
            final_max_tokens=99,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            [call["phase"] for call in agent.calls],
            ["intermediate", "intermediate", "final"],
        )
        self.assertEqual(
            [call["max_tokens"] for call in agent.calls],
            [7, 7, 99],
        )
        self.assertEqual(agent.legacy_calls, 0)

    def test_work_plan_keys_skip_completed_modes_and_emit_callbacks(self):
        direct = zebra_task_from_dict(task_record(id="direct-unit"))
        history = zebra_task_from_dict(
            task_record(
                id="history-unit",
                capability="history_memory",
                clue_turns=["Alice is in the first house."],
            )
        )
        plan = plan_zebra_work_items(
            [direct, history],
            ("incremental_state", "deferred_reasoning"),
        )
        self.assertEqual(
            [zebra_work_key(task.id, mode) for task, mode in plan],
            [
                ("direct-unit", "single"),
                ("history-unit", "incremental_state"),
                ("history-unit", "deferred_reasoning"),
            ],
        )
        started = []
        emitted = []

        results = evaluate_zebra_tasks(
            [direct, history],
            PhaseAwareRecordingAgent(),
            memory_modes=("incremental_state", "deferred_reasoning"),
            skip_keys={
                ("direct-unit", "single"),
                ("history-unit", "incremental_state"),
            },
            on_work_item_start=started.append,
            on_result=lambda result: emitted.append(zebra_result_key(result)),
        )

        self.assertEqual(started, [("history-unit", "deferred_reasoning")])
        self.assertEqual(emitted, [("history-unit", "deferred_reasoning")])
        self.assertEqual(
            [zebra_result_key(result) for result in results],
            [("history-unit", "deferred_reasoning")],
        )


if __name__ == "__main__":
    unittest.main()
