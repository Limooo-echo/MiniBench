"""Auditing paid-call evidence uses disposable, offline artifacts only."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from minibench.core.checkpoint import fingerprint_payload
from minibench.core.metrics import summarize_metrics

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("reasoning_audit", ROOT / "scripts/audit_reasoning_run.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def signed(value, field):
    return {**value, field: fingerprint_payload(value)}


def history_task():
    from minibench.datasets.one_stroke.dataset import one_stroke_task_from_dict
    return one_stroke_task_from_dict({
        "id": "history", "capability": "history_memory", "vertices": ["A", "B", "C", "D"],
        "edges": [["A", "B"], ["B", "C"], ["C", "D"]], "start": "A", "end": "D",
        "history_events": [{"action": "move", "edge_id": "e01", "from": "A", "to": "B"},
                           {"action": "move", "edge_id": "e02", "from": "B", "to": "C"}],
    })


class ReasoningAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.batch = Path(self.temporary.name) / "experiment"
        self.batch.mkdir()
        self.groups = {"zebra_direct": (1, 1, 2), "one_stroke_multimodal": (1, 1, 2)}
        expected = patch.object(audit, "EXPECTED_GROUPS", self.groups)
        expected.start()
        self.addCleanup(expected.stop)
        self.jobs = []
        for group, family, mode in (("zebra_direct", "zebra", None),
                                    ("one_stroke_multimodal", "one_stroke", "input:image")):
            self.jobs.append({"id": fingerprint_payload([group, "task", mode]), "group": group,
                              "family": family, "task_id": "task", "mode": mode, "logical_calls": 1, "planned_calls": 2})
        plan = {"jobs": self.jobs}
        write_json(self.batch / "work-plan.json", plan)
        manifest = {"groups": [{"id": group} for group in self.groups], "inputs": {},
                    "work_plan_sha256": fingerprint_payload(plan),
                    "agent": {"name": "direct", "max_format_repairs": 0},
                    "stage_policy": {"logical_max_tokens": 8092, "draft_max_tokens": 7068, "answer_max_tokens": 1024,
                                     "enable_thinking": False, "apply_to": "every_logical_call",
                                     "finalization_prompt_version": "qwen_flash_answer_reserve_20261014"},
                    "provider": {"model": "qwen3.8-flash", "max_retries": 0,
                                 "extra_body": {"enable_thinking": False}}}
        self.manifest = signed(manifest, "manifest_sha256")
        write_json(self.batch / "manifest.json", self.manifest)
        for job in self.jobs:
            self.make_job(job)
        write_json(self.batch / "status.json", {"status": "completed", "completed_total": 2,
                   "selected_job_ids": [j["id"] for j in self.jobs], "active_jobs": [], "failures": []})

    def make_job(self, job):
        image = job["family"] == "one_stroke"
        result = {"task_id": "task", "success": False, "raw_output": "not JSON",
                  "is_legal": None, "parsed": False, "cell_accuracy": 0 if not image else None,
                  "memory_mode": None, "input_mode": "image" if image else None,
                  "history_process_score": None, "graph_transcription_exact": False if image else None,
                  "metrics": {"llm_calls": 2, "usage_missing_calls": 0, "usage_available": True,
                              "token_usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                              "model_elapsed_seconds": .25, "task_elapsed_seconds": .5}}
        write_json(self.batch / "jobs" / (job["id"] + ".json"), signed({
            "manifest_sha256": self.manifest["manifest_sha256"], "job": job,
            "result": result, "execution": {"prior_call_records": 0, "task_time_scope": "current_attempt"}}, "record_sha256"))
        folder = self.batch / "raw_data" / job["group"] / job["id"]
        write_json(folder / "metadata.json", {"task_id": "task", "planned_calls": 2})
        first = {"model": "qwen3.8-flash", "enable_thinking": False, "max_tokens": 7068, "messages": [
            {"role": "system", "content": "original task rules"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
             if image else "task"}]}
        second = {**first, "max_tokens": 1024, "messages": [
            {"role": "system", "content": "finalize using original task rules"}, *first["messages"][1:],
            {"role": "user", "content": "Evidence:\n" + json.dumps({"original_system_messages": first["messages"][:1],
                "reasoning": "", "partial_answer": "draft response"})}]}
        calls = folder / "calls"
        for index, request in enumerate((first, second)):
            content = "draft response" if index == 0 else "not JSON"
            response = {"model": "qwen3.8-flash", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                        "choices": [{"finish_reason": "length", "message": {"content": content}}]}
            for name, value in (("request", request), ("response", response)):
                write_json(calls / f"{index:04d}.{name}.json", value)
                (calls / f"{index:04d}.{name}.raw").write_bytes(json.dumps(value).encode())
            record = {"status": "completed", "endpoint": "https://example.invalid/chat/completions",
                      "request_sha256": fingerprint_payload({"endpoint": "https://example.invalid/chat/completions", "payload": request}),
                      "response_raw_sha256": audit.digest(calls / f"{index:04d}.response.raw"),
                      "response": {"content": content, "usage": response["usage"],
                                   "finish_reason": "length", "elapsed_seconds": .125},
                      "original_elapsed_unknown": False}
            write_json(calls / f"{index:04d}.record.json", signed(record, "record_sha256"))
        group = self.batch / "groups" / job["group"]
        group.mkdir(parents=True)
        (group / "predictions.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
        write_json(group / "results.json", {"metrics": summarize_metrics([result])})

    def errors(self, report):
        return {entry["code"] for entry in report["errors"]}

    def test_model_mistakes_truncation_and_zero_recognition_are_not_pipeline_errors(self):
        report = audit.audit_run(self.batch)
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual((report["completed"], report["raw_calls"], report["verified_logical_pairs"]), (2, 4, 2))
        self.assertEqual((report["planned_logical_calls"], report["planned_physical_calls"]), (2, 4))
        visual = next(g for g in report["groups"] if g["group"] == "one_stroke_multimodal")
        self.assertEqual(visual["image_recognition_accuracy"], 0)
        self.assertIsNone(visual["accuracy_given_correct_recognition"])
        self.assertEqual(visual["correct_recognition_scored"], 0)
        self.assertIsNone(visual["legality_rate"])
        self.assertEqual(visual["raw"]["image_attachments"], 2)
        self.assertEqual(visual["raw"]["length_truncated"], 2)
        self.assertEqual(visual["costs"]["total_tokens"]["observed_total"], 30)

    def test_request_policy_and_actual_image_attachment_are_verified(self):
        job = self.jobs[1]
        path = self.batch / "raw_data" / job["group"] / job["id"] / "calls/0000.request.json"
        payload = audit.read_json(path)
        payload.update(enable_thinking=True, thinking_budget=100)
        payload["messages"] = []
        write_json(path, payload)
        errors = self.errors(audit.audit_run(self.batch))
        self.assertIn("request_policy_mismatch", errors)
        self.assertIn("image_attachment_count_mismatch", errors)
        self.assertIn("request_checksum_mismatch", errors)

    def test_tampered_tokens_and_derived_summary_are_detected(self):
        job_path = self.batch / "jobs" / (self.jobs[0]["id"] + ".json")
        wrapper = audit.read_json(job_path)
        wrapper["result"]["metrics"]["token_usage"]["total_tokens"] = 16
        wrapper.pop("record_sha256")
        write_json(job_path, signed(wrapper, "record_sha256"))
        errors = self.errors(audit.audit_run(self.batch))
        self.assertIn("result_token_total_mismatch", errors)
        self.assertIn("group_summary_metrics_mismatch", errors)
        self.assertIn("group_predictions_mismatch", errors)

    def test_missing_raw_record_fails_even_when_completed_job_exists(self):
        next((self.batch / "raw_data").rglob("*.record.json")).unlink()
        errors = self.errors(audit.audit_run(self.batch))
        self.assertIn("call_record_count_mismatch", errors)
        self.assertIn("raw_call_unreadable", errors)

    def test_smoke_uses_explicit_selection_and_does_not_demand_all_jobs(self):
        selected = [self.jobs[0]["id"]]
        write_json(self.batch / "selection.json", {"selected_job_ids": selected})
        status = audit.read_json(self.batch / "status.json")
        status.update(status="paused", completed_total=1)
        write_json(self.batch / "status.json", status)
        (self.batch / "jobs" / (self.jobs[1]["id"] + ".json")).unlink()
        report = audit.audit_run(self.batch, mode="smoke")
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(report["selected"], 1)
        self.assertIn("selected_jobs_incomplete", self.errors(audit.audit_run(self.batch)))

    def test_audit_writes_only_audit_json(self):
        original = {p.relative_to(self.batch): p.read_bytes() for p in self.batch.rglob("*") if p.is_file()}
        with patch("builtins.print"):
            self.assertEqual(audit.main([str(self.batch)]), 0)
        self.assertTrue(audit.read_json(self.batch / "audit.json")["passed"])
        for relative, contents in original.items():
            self.assertEqual((self.batch / relative).read_bytes(), contents)

    def test_duplicate_work_key_is_rejected(self):
        plan = audit.read_json(self.batch / "work-plan.json")
        duplicate = copy.deepcopy(plan["jobs"][0])
        duplicate["id"] = "different-id"
        plan["jobs"].append(duplicate)
        write_json(self.batch / "work-plan.json", plan)
        self.assertIn("duplicate_planned_work_keys", self.errors(audit.audit_run(self.batch)))

    def test_real_runner_artifacts_pass_audit_with_offline_http(self):
        from tests.test_reasoning_server import ReasoningServerTests, ImmediatePool, response, runner
        fixture = ReasoningServerTests()
        fixture.setUp()
        try:
            fixture.prepare()
            answers = iter(["draft", fixture.zebra_answer, "draft", fixture.graph_answer, "draft", fixture.graph_answer])
            with patch.object(runner, "ProcessPoolExecutor", ImmediatePool), patch(
                "urllib.request.urlopen", side_effect=lambda *args, **kwargs: response(next(answers))
            ) as transport:
                self.assertEqual(runner.run(fixture.batch, resume=False, workers=2), 0)
                self.assertEqual(transport.call_count, 6)
            with patch.object(audit, "EXPECTED_GROUPS", {"zebra": (1, 1, 2), "visual": (2, 2, 4)}):
                report = audit.audit_run(fixture.batch)
            self.assertTrue(report["passed"], report["errors"])
            self.assertEqual(report["raw_calls"], 6)
            visual = next(g for g in report["groups"] if g["group"] == "visual")
            self.assertEqual(visual["image_records"], 1)
            self.assertEqual(visual["raw"]["image_attachments"], 2)
        finally:
            fixture.doCleanups()

    def test_second_stage_budget_draft_and_images_cannot_change(self):
        job = self.jobs[1]
        path = self.batch / "raw_data" / job["group"] / job["id"] / "calls/0001.request.json"
        payload = audit.read_json(path)
        payload["max_tokens"] = 4096
        payload["messages"][-1]["content"] = "missing first-stage draft"
        payload["messages"][1]["content"][0]["image_url"]["url"] = "different image"
        write_json(path, payload)
        errors = self.errors(audit.audit_run(self.batch))
        self.assertIn("request_policy_mismatch", errors)
        self.assertIn("second_stage_draft_evidence_mismatch", errors)
        self.assertIn("second_stage_image_mismatch", errors)

    def test_history_steps_use_logical_calls_not_http_request_count(self):
        checker = audit.Audit(self.batch)
        checker.history_tasks[("history", "history")] = history_task()
        job = {"group": "history", "id": "h", "task_id": "history", "family": "one_stroke", "logical_calls": 3, "planned_calls": 6}
        result = {"success": False, "is_legal": True, "memory_mode": "incremental_state", "history_process_score": .5,
                  "raw_output": '{"path":["C"]}', "legality_semantics": "final_completion_prefix_v1", "legality_reasons": [],
                  "history_step_audits": [{"is_legal": True, "state_exact": True}, {"is_legal": False, "state_exact": False}]}
        observed = checker.observations(job, result)
        self.assertEqual((observed["history_steps_expected"], observed["history_steps_recorded"]), (2, 2))
        self.assertEqual(observed["history_final_legality_verified"], 1)
        self.assertEqual(checker.errors, [])

    def test_history_final_legality_is_rescored_for_both_modes(self):
        from minibench.datasets.one_stroke.evaluation import score_one_stroke_history_legality
        task = history_task()
        for mode in ("incremental_state", "step_history_only"):
            for raw, expected in (("{\"path\":[\"C\"]}", True), ("{\"path\":[\"C\",\"D\"]}", True),
                                  ("{\"path\":[\"C\",\"B\"]}", False), ("{\"path\":[\"A\"]}", False),
                                  ("{\"path\":[\"C\",\"D\",\"C\"]}", False), ("{\"path\":[]}", False),
                                  ("not JSON", None), ("{\"solvable\":false}", None)):
                with self.subTest(mode=mode, raw=raw):
                    checker = audit.Audit(self.batch)
                    checker.history_tasks[("history", task.id)] = task
                    job = {"group": "history", "id": "h", "task_id": task.id, "family": "one_stroke", "logical_calls": 3}
                    actual, reasons = score_one_stroke_history_legality(task, raw)
                    self.assertIs(actual, expected)
                    result = {"success": False, "is_legal": expected, "memory_mode": mode,
                              "raw_output": raw, "legality_semantics": "final_completion_prefix_v1",
                              "legality_reasons": reasons, "history_process_score": 1 if mode == "incremental_state" else None,
                              "history_step_audits": [{"is_legal": True, "state_exact": True}] * 2 if mode == "incremental_state" else []}
                    observed = checker.observations(job, result)
                    self.assertEqual(checker.errors, [])
                    self.assertEqual(observed["history_final_legality_observed"], int(expected is not None))
                    result["is_legal"] = not expected if expected is not None else True
                    checker.observations(job, result)
                    self.assertIn("history_final_legality_mismatch", self.errors({"errors": checker.errors}))
                    result["is_legal"], result["legality_semantics"] = expected, None
                    checker.observations(job, result)
                    self.assertIn("history_legality_semantics_mismatch", self.errors({"errors": checker.errors}))

    def test_history_scope_is_explicit_and_does_not_relax_default_coverage(self):
        self.assertEqual(audit.HISTORY_SCOPE_GROUPS, {"one_stroke_history": (200, 2198, 4396)})
        self.assertIn("formal_group_coverage_mismatch", self.errors(audit.audit_run(self.batch, scope="one-stroke-history")))
        with self.assertRaisesRegex(ValueError, "unknown audit scope"):
            audit.audit_run(self.batch, scope="automatic")

    def test_history_only_runner_integration_and_original_final_response_evidence(self):
        from tests.test_reasoning_server import ReasoningServerTests, ImmediatePool, response, runner
        fixture = ReasoningServerTests()
        fixture.setUp()
        try:
            task = {"id": "history", "capability": "history_memory", "vertices": ["A", "B", "C"],
                    "edges": [["A", "B"], ["B", "C"]], "start": "A", "end": "C",
                    "history_events": [{"action": "move", "edge_id": "e01", "from": "A", "to": "B"}]}
            (fixture.batch / "history.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
            write_json(fixture.batch / "experiment-plan.json", {"groups": [{"id": "one_stroke_history",
                       "family": "one_stroke", "task_path": "history.jsonl", "evaluation": {}}]})
            _, _, _, jobs = fixture.prepare()
            answers = []
            for job in jobs:
                update = ({"step": 1} if job["mode"] == "memory:step_history_only" else
                          {"current_vertex": "B", "used_edges": ["e01"], "remaining_edges": ["e02"]})
                # An incomplete one-vertex prefix is legal but not a correct completion.
                answers.extend(["draft", json.dumps(update), "draft", '{"path":["B"]}'])
            replies = iter(answers)
            with patch.object(runner, "ProcessPoolExecutor", ImmediatePool), patch(
                "urllib.request.urlopen", side_effect=lambda *a, **k: response(next(replies))
            ) as transport:
                self.assertEqual(runner.run(fixture.batch, resume=False, workers=2), 0)
                self.assertEqual(transport.call_count, 8)
            with patch.object(audit, "HISTORY_SCOPE_GROUPS", {"one_stroke_history": (2, 4, 8)}):
                report = audit.audit_run(fixture.batch, scope="one-stroke-history")
                self.assertTrue(report["passed"], report["errors"])
                self.assertEqual((report["planned"], report["planned_logical_calls"], report["raw_calls"]), (2, 4, 8))
                self.assertEqual(report["scope"], "one-stroke-history")
                group = report["groups"][0]
                self.assertEqual(group["accuracy"], 0)
                self.assertEqual((group["legality_rate"], group["legality_observed"]), (1, 2))
                for mode in ("incremental_state", "step_history_only"):
                    self.assertEqual(group["by_mode"][mode]["legality_observed"], 1)
                self.assertEqual(group["state_audits"]["history_steps_recorded"], 1)
                self.assertEqual(group["state_audits"]["history_final_legality_verified"], 2)
                self.assertIn("formal_group_coverage_mismatch", self.errors(audit.audit_run(fixture.batch)))
                with patch("builtins.print"):
                    self.assertEqual(audit.main([str(fixture.batch), "--scope", "one-stroke-history", "--mode", "smoke"]), 0)
                # Even a correctly re-signed job cannot substitute another final output.
                path = fixture.batch / "jobs" / (jobs[0]["id"] + ".json")
                payload = audit.read_json(path)
                payload.pop("record_sha256")
                payload["result"]["raw_output"] = '{"path":["B","C"]}'
                write_json(path, signed(payload, "record_sha256"))
                errors = self.errors(audit.audit_run(fixture.batch, scope="one-stroke-history"))
                self.assertIn("history_final_output_evidence_mismatch", errors)
                # The explicit scope still rejects a one-mode plan, even with matching totals.
                plan = audit.read_json(fixture.batch / "work-plan.json")
                plan["jobs"][1]["mode"] = "memory:incremental_state"
                write_json(fixture.batch / "work-plan.json", plan)
                self.assertIn("history_mode_coverage_mismatch",
                              self.errors(audit.audit_run(fixture.batch, scope="one-stroke-history")))
        finally:
            fixture.doCleanups()


if __name__ == "__main__":
    unittest.main()
