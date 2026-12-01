import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from minibench.tasks.one_stroke import OneStrokeTaskAdapter


def one_stroke_result_from_dict(raw):
    return OneStrokeTaskAdapter().deserialize_result(raw, tasks_by_id={}, evaluation_config={})
from minibench.datasets.one_stroke.dataset import (
    OneStrokeHistoryEvent,
    one_stroke_task_from_dict,
    simulate_one_stroke_history,
)
from minibench.datasets.one_stroke.evaluation import (
    ONE_STROKE_LEGALITY_SEMANTICS,
    audit_one_stroke_history,
    evaluate_one_stroke_tasks,
    score_one_stroke_history_legality,
    summarize_one_stroke,
)


class StateSequenceAgent:
    def __init__(self, states, final_path, *, final_output=None):
        self.states = iter(states)
        self.final_path = final_path
        self.final_output = final_output

    def generate_messages_for_phase(self, messages, task, *, phase, **kwargs):
        if phase == "final":
            return (
                json.dumps({"path": self.final_path})
                if self.final_output is None else self.final_output
            )
        output = next(self.states)
        return output if isinstance(output, str) else json.dumps(output)


def chain_task():
    return one_stroke_task_from_dict({
        "id": "ordered-history", "capability": "history_memory",
        "vertices": ["A", "B", "C", "D"],
        "edges": [["A", "B"], ["B", "C"], ["C", "D"]],
        "start": "A", "end": "D",
        "history_events": [
            {"action": "move", "edge_id": "e01", "from": "A", "to": "B"},
            {"action": "move", "edge_id": "e02", "from": "B", "to": "C"},
            {"action": "move", "edge_id": "e03", "from": "C", "to": "D"},
        ],
    })


def exact_outputs(task):
    outputs = []
    for step in range(1, len(task.history_events) + 1):
        state = simulate_one_stroke_history(
            replace(task, history_events=task.history_events[:step])
        )
        outputs.append({
            "current_vertex": state.current_vertex,
            "used_edges": list(state.used_edge_ids),
            "remaining_edges": list(state.remaining_edge_ids),
        })
    return outputs


class OneStrokeHistoryLegalityTests(unittest.TestCase):
    def history_result(self, task, path, mode, *, final_output=None):
        states = exact_outputs(task) if mode == "incremental_state" else [
            {"step": step} for step in range(1, len(task.history_events) + 1)
        ]
        return evaluate_one_stroke_tasks(
            [task], StateSequenceAgent(states, path, final_output=final_output),
            memory_modes=(mode,),
        )[0]

    def test_intermediate_discontinuity_does_not_override_final_legality(self):
        task = chain_task()
        states = exact_outputs(task)
        # A-B, C-D, B-C has the right final edge set, but cannot be walked in order.
        states[1] = {
            "current_vertex": "D", "used_edges": ["e01", "e03"],
            "remaining_edges": ["e02"],
        }
        result = evaluate_one_stroke_tasks(
            [task], StateSequenceAgent(states, ["D"]),
            memory_modes=("incremental_state",),
        )[0]
        self.assertTrue(result.success)
        self.assertEqual(result.score, 1.0)
        self.assertTrue(result.is_legal)
        self.assertEqual(result.legality_semantics, ONE_STROKE_LEGALITY_SEMANTICS)
        self.assertAlmostEqual(result.history_process_score, 2 / 3)
        self.assertEqual([a["is_legal"] for a in result.history_step_audits],
                         [True, False, False])
        self.assertIn("disconnected_move:e03:B->D",
                      result.history_step_audits[1]["legality_reasons"])
        self.assertEqual(summarize_one_stroke([result])["legality_rate"], 1.0)

    def test_edge_list_order_is_not_traversal_order(self):
        task = chain_task()
        states = exact_outputs(task)
        for state in states:
            state["used_edges"].reverse()
            state["remaining_edges"].reverse()
        result = evaluate_one_stroke_tasks(
            [task], StateSequenceAgent(states, ["D"]),
            memory_modes=("incremental_state",),
        )[0]
        self.assertTrue(result.is_legal)
        self.assertEqual(result.history_process_score, 1.0)

    def test_parallel_edges_and_latest_move_undo(self):
        task = one_stroke_task_from_dict({
            "id": "parallel-undo", "capability": "history_memory",
            "vertices": ["A", "B", "C"],
            "edges": [["A", "B"], ["A", "B"], ["A", "C"]],
            "start": "A", "end": "C",
            "history_events": [
                {"action": "move", "edge_id": "e01", "from": "A", "to": "B"},
                {"action": "move", "edge_id": "e02", "from": "B", "to": "A"},
                {"action": "undo", "edge_id": "e02", "from": "A", "to": "B"},
            ],
        })
        states = exact_outputs(task)
        audits = audit_one_stroke_history(task, [json.dumps(s) for s in states])
        self.assertTrue(all(a["is_legal"] for a in audits))
        states[-1]["used_edges"] = ["e02"]
        states[-1]["remaining_edges"] = ["e01", "e03"]
        audits = audit_one_stroke_history(task, [json.dumps(s) for s in states])
        self.assertFalse(audits[-1]["is_legal"])
        self.assertIn("undo_not_latest_move", audits[-1]["legality_reasons"])

    def test_wrong_but_continuous_state_is_legal(self):
        task = one_stroke_task_from_dict({
            "id": "alternative-continuous", "capability": "history_memory",
            "vertices": ["A", "B", "C"],
            "edges": [["A", "B"], ["B", "C"], ["C", "A"]],
            "start": "A", "end": "A",
            "history_events": [
                {"action": "move", "edge_id": "e01", "from": "A", "to": "B"},
            ],
        })
        audit = audit_one_stroke_history(task, [json.dumps({
            "current_vertex": "C", "used_edges": ["e03"],
            "remaining_edges": ["e01", "e02"],
        })])[0]
        self.assertTrue(audit["is_legal"])
        self.assertFalse(audit["state_exact"])

    def test_invalid_intermediate_json_does_not_hide_final_legality(self):
        task = chain_task()
        states = exact_outputs(task)
        states[0] = "not json"
        result = evaluate_one_stroke_tasks(
            [task], StateSequenceAgent(states, ["D"]),
            memory_modes=("incremental_state",),
        )[0]
        self.assertTrue(result.is_legal)
        self.assertIsNone(result.history_step_audits[0]["is_legal"])
        self.assertAlmostEqual(result.history_process_score, 2 / 3)
        self.assertEqual(summarize_one_stroke([result])["legality_denominator"], 1)

    def test_ack_only_history_has_no_observed_state_metrics(self):
        result = evaluate_one_stroke_tasks(
            [chain_task()], StateSequenceAgent([{"step": i} for i in (1, 2, 3)], ["D"]),
            memory_modes=("step_history_only",),
        )[0]
        self.assertTrue(result.success)
        self.assertTrue(result.is_legal)
        self.assertIsNone(result.history_process_score)
        self.assertEqual(result.history_step_audits, ())

    def test_non_history_result_has_no_legality_or_process_score(self):
        task = replace(chain_task(), capability="direct", history_events=())

        class WrongPathAgent:
            def generate(self, prompt, task):
                return '{"path":["A","D"]}'

        result = evaluate_one_stroke_tasks([task], WrongPathAgent())[0]
        self.assertFalse(result.success)
        self.assertIsNone(result.is_legal)
        self.assertIsNone(result.history_process_score)
        self.assertIsNone(result.legality_semantics)
        self.assertEqual(result.legality_reasons, [])

    def test_multimodal_modes_have_no_legality_observation(self):
        task = replace(chain_task(), capability="multimodal", history_events=(),
                       image_path=Path("unused-by-test.png"))

        class MultimodalAgent:
            def generate(self, prompt, task):
                return json.dumps({
                    "recognized_vertices": list(task.vertices),
                    "recognized_edges": [list(edge) for edge in task.edges],
                    "solvable": True, "path": ["A", "B", "C", "D"],
                })

            def generate_multimodal(self, prompt, task, **kwargs):
                return self.generate(prompt, task)

        results = evaluate_one_stroke_tasks(
            [task], MultimodalAgent(), input_modes=("text", "image"),
        )
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertTrue(result.success)
            self.assertIsNone(result.is_legal)
            self.assertIsNone(result.legality_semantics)
            self.assertIsNone(result.history_process_score)

    def test_audits_round_trip_and_legacy_records_remain_loadable(self):
        task = chain_task()
        result = evaluate_one_stroke_tasks(
            [task], StateSequenceAgent(exact_outputs(task), ["D"]),
            memory_modes=("incremental_state",),
        )[0]
        payload = json.loads(json.dumps(asdict(result)))
        self.assertEqual(one_stroke_result_from_dict(payload), result)
        for field in (
            "is_legal", "history_process_score", "history_step_audits",
            "legality_semantics", "legality_reasons",
        ):
            del payload[field]
        legacy = one_stroke_result_from_dict(payload)
        self.assertIsNone(legacy.is_legal)
        self.assertIsNone(legacy.history_process_score)
        self.assertEqual(legacy.history_step_audits, ())
        self.assertIsNone(legacy.legality_semantics)
        self.assertEqual(legacy.legality_reasons, [])

    def test_legal_incomplete_and_zero_step_prefix_in_both_modes(self):
        task = chain_task()
        task = replace(task, history_events=task.history_events[:1])
        for mode in ("incremental_state", "step_history_only"):
            for path in (["B"], ["B", "C"], ["B", "C", "D"]):
                with self.subTest(mode=mode, path=path):
                    result = self.history_result(task, path, mode)
                    self.assertTrue(result.is_legal)
                    self.assertEqual(result.legality_reasons, [])
                    self.assertEqual(result.success, len(path) == 3)
                    self.assertEqual(result.score, float(len(path) == 3))
                    self.assertEqual(result.legality_semantics, "final_completion_prefix_v1")
                    summary = summarize_one_stroke([result])
                    self.assertEqual(summary["legality_denominator"], 1)
                    self.assertEqual(summary["by_memory_mode"][mode]["legality_rate"], 1.0)

    def test_illegal_final_paths_in_both_modes(self):
        task = chain_task()
        task = replace(task, history_events=task.history_events[:1])
        cases = (
            ([], "empty_path"),
            (["C", "D"], "wrong_completion_start:expected=B,actual=C"),
            (["B", "A"], "nonexistent_remaining_edge:1:B-A"),
            (["B", "D"], "nonexistent_remaining_edge:1:B-D"),
            (["B", "C", "B"], "reused_remaining_edge:2:C-B"),
            (["B", "X"], "unknown_vertices:X"),
        )
        for mode in ("incremental_state", "step_history_only"):
            for path, reason in cases:
                with self.subTest(mode=mode, path=path):
                    result = self.history_result(task, path, mode)
                    self.assertFalse(result.is_legal)
                    self.assertFalse(result.success)
                    self.assertIn(reason, result.legality_reasons)

    def test_undo_restores_edge_for_final_prefix_in_both_modes(self):
        task = chain_task()
        task = replace(task, history_events=(
            task.history_events[0], OneStrokeHistoryEvent("undo", "e01", "B", "A"),
        ))
        for mode in ("incremental_state", "step_history_only"):
            with self.subTest(mode=mode):
                result = self.history_result(task, ["A", "B"], mode)
                self.assertTrue(result.is_legal)
                self.assertFalse(result.success)

    def test_legal_prefix_need_not_have_a_remaining_completion(self):
        task = one_stroke_task_from_dict({
            "id": "dead-end-prefix", "capability": "history_memory",
            "vertices": ["A", "B", "C", "D", "E"],
            "edges": [["B", "A"], ["A", "C"], ["C", "D"], ["D", "A"], ["A", "E"]],
            "start": "B", "end": "E",
            "history_events": [
                {"action": "move", "edge_id": "e01", "from": "B", "to": "A"},
            ],
        })
        for mode in ("incremental_state", "step_history_only"):
            with self.subTest(mode=mode):
                result = self.history_result(task, ["A", "E"], mode)
                self.assertTrue(result.is_legal)
                self.assertFalse(result.success)

    def test_final_prefix_preserves_parallel_edge_multiplicity(self):
        task = one_stroke_task_from_dict({
            "id": "parallel-prefix", "capability": "history_memory",
            "vertices": ["A", "B", "C"],
            "edges": [["A", "B"], ["A", "B"], ["A", "B"], ["B", "C"]],
            "start": "A", "end": "C",
            "history_events": [
                {"action": "move", "edge_id": "e01", "from": "A", "to": "B"},
            ],
        })
        for mode in ("incremental_state", "step_history_only"):
            for path, legal, success in (
                (["B", "A", "B"], True, False),
                (["B", "A", "B", "C"], True, True),
                (["B", "A", "B", "A"], False, False),
            ):
                with self.subTest(mode=mode, path=path):
                    result = self.history_result(task, path, mode)
                    self.assertEqual(result.is_legal, legal)
                    self.assertEqual(result.success, success)
                    if not legal:
                        self.assertIn("reused_remaining_edge:3:B-A", result.legality_reasons)

    def test_unobservable_final_path_stays_none_in_both_modes(self):
        task = chain_task()
        task = replace(task, history_events=task.history_events[:1])
        for mode in ("incremental_state", "step_history_only"):
            for output, reason in (
                ("not json", "missing_or_invalid_path"),
                ("{}", "missing_or_invalid_path"),
                ('{"path":null}', "missing_or_invalid_path"),
                ('{"path":"B-C"}', "missing_or_invalid_path"),
                ('{"path":[1,"C"]}', "missing_or_invalid_path"),
                ('{"solvable":false}', "no_solution_claim"),
                ('{"solvable":false,"path":["B","C"]}', "no_solution_claim"),
            ):
                with self.subTest(mode=mode, output=output):
                    result = self.history_result(task, None, mode, final_output=output)
                    self.assertIsNone(result.is_legal)
                    self.assertEqual(result.legality_reasons, [f"no_observable_path:{reason}"])
                    summary = summarize_one_stroke([result])
                    self.assertEqual(summary["legality_denominator"], 0)
                    self.assertIsNone(summary["legality_rate"])

    def test_legality_uses_existing_path_extraction_semantics(self):
        task = chain_task()
        task = replace(task, history_events=task.history_events[:1])
        for output in ('{"vertices":["B"]}', 'Answer: {"path":["B"]}'):
            with self.subTest(output=output):
                self.assertEqual(score_one_stroke_history_legality(task, output), (True, []))


if __name__ == "__main__":
    unittest.main()
