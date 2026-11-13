"""Offline checks for the shared reasoning task pool; no live model calls."""
from concurrent.futures import Future
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_reasoning_server as runner
from minibench.core.checkpoint import atomic_write_json, read_json_object


def response(content, *, finish_reason="stop"):
    return BytesIO(json.dumps({"id": "offline", "model": "qwen3.8-flash", "choices": [
        {"finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode())


class ImmediatePool:
    submitted = []

    def __init__(self, *, max_workers, **kwargs):
        self.capacity = max_workers

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, function, *args):
        self.submitted.append(args[2]["id"])
        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future


class ReasoningServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.batch = Path(self.temp.name)
        zebra = {"id": "z1", "size": "2*2", "puzzle": "Assign the two people and drinks.",
                 "solution": {"header": ["House", "Name", "Drink"],
                              "rows": [["1", "Alice", "tea"], ["2", "Bob", "milk"]]}}
        graph = {"id": "g1", "vertices": ["A", "B"], "edges": [["A", "B"]],
                 "start": "A", "end": "B", "solution_exists": True,
                 "capability": "multimodal", "source_task_id": "original", "image": "graph.png"}
        (self.batch / "zebra.jsonl").write_text(json.dumps(zebra) + "\n", encoding="utf-8")
        (self.batch / "graph.jsonl").write_text(json.dumps(graph) + "\n", encoding="utf-8")
        # ImageAttachment validates the MIME header. No renderer is involved.
        (self.batch / "graph.png").write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        atomic_write_json(self.batch / "experiment-plan.json", {"groups": [
            {"id": "zebra", "family": "zebra", "task_path": "zebra.jsonl", "evaluation": {}},
            {"id": "visual", "family": "one_stroke", "task_path": "graph.jsonl",
             "evaluation": {"input_modes": ["text", "image"]}},
        ]})
        self.zebra_answer = json.dumps({"solution": {
            "House 1": {"Name": "Alice", "Drink": "tea"},
            "House 2": {"Name": "Bob", "Drink": "milk"}}})
        self.graph_answer = json.dumps({"vertices": ["A", "B"], "edges": [["A", "B"]],
                                       "solvable": True, "path": ["A", "B"]})
        self.env = patch.dict(os.environ, {"DASHSCOPE_API_KEY": "offline-secret"})
        self.env.start()
        self.addCleanup(self.env.stop)
        # Other agents may edit unrelated scripts while this suite runs.
        source = patch.object(runner, "source_hash", return_value="offline-source")
        source.start()
        self.addCleanup(source.stop)
        ImmediatePool.submitted = []

    def prepare(self):
        return runner.inspect_manifest(self.batch, prepare=True, check_prefixes=True)

    def test_prepare_freezes_inputs_without_api_and_detects_changed_image(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("no API")) as transport:
            manifest, groups, _, jobs = self.prepare()
            runner.inspect_manifest(self.batch, check_prefixes=True)
        transport.assert_not_called()
        self.assertEqual(len(jobs), 3)
        self.assertEqual(sum(job["planned_calls"] for job in jobs), 6)
        self.assertEqual(sum(job["logical_calls"] for job in jobs), 3)
        self.assertEqual(groups["visual"]["evaluation"]["final_max_tokens"], 8092)
        self.assertEqual(manifest["stage_policy"], runner.STAGE_POLICY)
        self.assertFalse(manifest["provider"]["extra_body"]["enable_thinking"])
        (self.batch / "graph.png").write_bytes(b"\x89PNG\r\n\x1a\nchanged")
        with self.assertRaisesRegex(ValueError, "frozen source"):
            runner.inspect_manifest(self.batch)

    def test_actual_image_request_raw_usage_trace_and_replay(self):
        manifest, groups, tasks, jobs = self.prepare()
        job = next(job for job in jobs if job["mode"] == "input:image")
        with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: response(self.graph_answer)) as transport:
            result = runner.run_job(self.batch, manifest["manifest_sha256"], job,
                                    tasks["visual"]["g1"], groups["visual"])
        self.assertEqual(transport.call_count, 2)
        requests = [json.loads(call.args[0].data) for call in transport.call_args_list]
        self.assertEqual([request["max_tokens"] for request in requests], [7068, 1024])
        attachments = []
        for request in requests:
            self.assertIs(request["enable_thinking"], False)
            self.assertIs(request["preserve_thinking"], False)
            self.assertNotIn("thinking_budget", request)
            attachments.append([part for message in request["messages"]
                                if isinstance(message["content"], list) for part in message["content"]
                                if part.get("type") == "image_url"])
        self.assertTrue(attachments[0])
        self.assertEqual(attachments[0], attachments[1])
        evidence = json.loads(requests[1]["messages"][-1]["content"].split(
            "Existing reasoning and partial answer:\n", 1)[1])
        self.assertEqual(evidence["partial_answer"], self.graph_answer)
        self.assertEqual(evidence["original_system_messages"],
                         [m for m in requests[0]["messages"] if m["role"] == "system"])
        self.assertTrue(result["success"])
        self.assertEqual(result["metrics"]["token_usage"]["total_tokens"], 30)
        self.assertEqual(result["metrics"]["llm_calls"], 2)
        self.assertIn("trace", result["metrics"])
        with patch("urllib.request.urlopen", side_effect=AssertionError("no duplicate charge")):
            replay = runner.run_job(self.batch, manifest["manifest_sha256"], job,
                                    tasks["visual"]["g1"], groups["visual"])
        self.assertEqual(replay["metrics"]["token_usage"], result["metrics"]["token_usage"])
        loaded = runner.load_completed(self.batch, manifest, jobs)
        self.assertEqual(set(loaded), {job["id"]})
        for path in (self.batch / "raw_data").rglob("*"):
            if path.is_file():
                self.assertNotIn("offline-secret", path.read_text(encoding="utf-8"))

    def test_smoke_resume_keeps_completed_jobs_and_rejects_implicit_restart(self):
        self.prepare()
        with patch.object(runner, "ProcessPoolExecutor", ImmediatePool), patch(
            "urllib.request.urlopen", side_effect=lambda *a, **kw: response(self.zebra_answer)
        ) as transport:
            self.assertEqual(runner.run(self.batch, resume=False, workers=2, smoke=True, max_new=1), 0)
            self.assertEqual(transport.call_count, 2)
        self.assertEqual(read_json_object(self.batch / "status.json")["status"], "paused")
        with self.assertRaisesRegex(ValueError, "resume explicitly"):
            runner.run(self.batch, resume=False)
        with patch.object(runner, "ProcessPoolExecutor", ImmediatePool), patch(
            "urllib.request.urlopen", side_effect=lambda *a, **kw: response(self.graph_answer)
        ) as transport:
            self.assertEqual(runner.run(self.batch, resume=True, workers=2, smoke=True), 0)
            self.assertEqual(transport.call_count, 4)
        status = read_json_object(self.batch / "status.json")
        self.assertEqual((status["status"], status["completed_total"]), ("completed", 3))
        self.assertEqual(len(set(ImmediatePool.submitted)), 3)
        summary = read_json_object(self.batch / "groups/visual/results.json")
        self.assertEqual(summary["metrics"]["observations"]["image_records"], 1)

    def test_failure_stops_new_submissions_and_drains_completed_paid_work(self):
        self.prepare()
        calls = iter([RuntimeError("offline transport failure"), self.graph_answer, self.graph_answer])

        def transport(*args, **kwargs):
            answer = next(calls)
            if isinstance(answer, Exception):
                raise answer
            return response(answer)

        with patch.object(runner, "ProcessPoolExecutor", ImmediatePool), patch("urllib.request.urlopen", side_effect=transport):
            self.assertEqual(runner.run(self.batch, resume=False, workers=2), 1)
        status = read_json_object(self.batch / "status.json")
        self.assertEqual(status["status"], "interrupted")
        self.assertEqual(status["completed_total"], 1)
        self.assertEqual(len(ImmediatePool.submitted), 2)
        self.assertEqual(len(list((self.batch / "jobs").glob("*.json"))), 1)

    def test_global_worker_limit(self):
        with self.assertRaisesRegex(ValueError, "1 to 32"):
            runner.run(self.batch, resume=False, workers=33)

    def test_history_state_ack_and_final_all_use_two_stages(self):
        task = {"id": "history", "capability": "history_memory",
                "vertices": ["A", "B", "C"], "edges": [["A", "B"], ["B", "C"]],
                "start": "A", "end": "C", "history_events": [
                    {"action": "move", "edge_id": "e01", "from": "A", "to": "B"}]}
        (self.batch / "history.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
        atomic_write_json(self.batch / "experiment-plan.json", {"groups": [
            {"id": "history", "family": "one_stroke", "task_path": "history.jsonl",
             "evaluation": {"state_max_tokens": 512, "ack_max_tokens": 32, "final_max_tokens": 1024}}
        ]})
        manifest, groups, tasks, jobs = self.prepare()
        evaluation = groups["history"]["evaluation"]
        for name in ("state_max_tokens", "ack_max_tokens", "final_max_tokens"):
            self.assertEqual(evaluation[name], 8092)
        for job in jobs:
            with self.subTest(mode=job["mode"]):
                self.assertEqual((job["logical_calls"], job["planned_calls"]), (2, 4))
                update = ({"step": 1} if job["mode"] == "memory:step_history_only" else
                          {"current_vertex": "B", "used_edges": ["e01"], "remaining_edges": ["e02"]})
                answers = iter([
                    (None, "length"), (json.dumps(update), "stop"),
                    ('{"unfinished":', "length"), ('{"path":["B","C"]}', "stop")])

                def transport(*args, **kwargs):
                    content, finish = next(answers)
                    return response(content, finish_reason=finish)

                with patch("urllib.request.urlopen", side_effect=transport) as sent:
                    result = runner.run_job(self.batch, manifest["manifest_sha256"], job,
                                            tasks["history"]["history"], groups["history"])
                self.assertTrue(result["success"])
                self.assertEqual(result["metrics"]["llm_calls"], 4)
                self.assertEqual(result["metrics"]["token_usage"]["total_tokens"], 60)
                payloads = [json.loads(call.args[0].data) for call in sent.call_args_list]
                self.assertEqual([payload["max_tokens"] for payload in payloads], [7068, 1024, 7068, 1024])
                self.assertTrue(all(payload["enable_thinking"] is False for payload in payloads))
                folder = self.batch / "raw_data/history" / job["id"] / "calls"
                self.assertEqual(len(list(folder.glob("*.record.json"))), 4)

    def test_truncated_answers_are_scored_with_finish_reason_cost_and_no_retry(self):
        manifest, groups, tasks, jobs = self.prepare()
        for job in jobs:
            with self.subTest(family=job["family"], mode=job["mode"]):
                with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: response(
                    '{"unfinished":', finish_reason="length"
                )) as transport:
                    result = runner.run_job(self.batch, manifest["manifest_sha256"], job,
                                            tasks[job["group"]][job["task_id"]], groups[job["group"]])
                self.assertEqual(transport.call_count, 2)
                self.assertFalse(result["success"])
                self.assertEqual(result["raw_output"], '{"unfinished":')
                self.assertEqual(result["metrics"]["token_usage"]["total_tokens"], 30)
                call = read_json_object(self.batch / "raw_data" / job["group"] / job["id"] / "calls/0000.record.json")
                self.assertEqual(call["response"]["finish_reason"], "length")
                self.assertIn('"finish_reason": "length"', json.dumps(result["metrics"]["trace"]))
        self.assertEqual(len(runner.load_completed(self.batch, manifest, jobs)), 3)

    def test_paid_draft_replays_and_only_unpaid_final_is_sent_on_resume(self):
        manifest, groups, tasks, jobs = self.prepare()
        job = jobs[0]
        with patch.object(runner, "observe_completed_answers"), patch(
            "urllib.request.urlopen", return_value=response('{"unfinished":', finish_reason="length")
        ) as transport:
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                runner.run_job(self.batch, manifest["manifest_sha256"], job, tasks["zebra"]["z1"], groups["zebra"])
        self.assertEqual(transport.call_count, 1)
        folder = self.batch / "raw_data/zebra" / job["id"] / "calls"
        self.assertTrue((folder / "0000.response.raw").is_file())
        self.assertFalse((folder / "0000.record.json").exists())
        with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: response(self.zebra_answer)) as transport:
            result = runner.run_job(self.batch, manifest["manifest_sha256"], job, tasks["zebra"]["z1"], groups["zebra"])
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(json.loads(transport.call_args.args[0].data)["max_tokens"], 1024)
        self.assertTrue(result["success"])
        self.assertEqual(result["metrics"]["llm_calls"], 2)
        self.assertEqual(result["metrics"]["token_usage"]["total_tokens"], 30)
        self.assertTrue(read_json_object(folder / "0000.record.json")["original_elapsed_unknown"])
        with patch("urllib.request.urlopen", side_effect=AssertionError("no duplicate charge")):
            replay = runner.run_job(self.batch, manifest["manifest_sha256"], job, tasks["zebra"]["z1"], groups["zebra"])
        self.assertEqual(replay["metrics"]["token_usage"], result["metrics"]["token_usage"])

    def test_empty_completed_content_is_recorded_and_scored(self):
        manifest, groups, tasks, jobs = self.prepare()
        job = jobs[0]
        with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: response(None, finish_reason="length")) as transport, patch(
            "minibench.factory.providers.perf_counter", side_effect=[100.0, 101.0, 102.0, 200.0, 201.0, 202.0]
        ):
            result = runner.run_job(self.batch, manifest["manifest_sha256"], job, tasks["zebra"]["z1"], groups["zebra"])
        self.assertEqual(transport.call_count, 2)
        self.assertFalse(result["success"])
        self.assertEqual(result["raw_output"], "")
        self.assertEqual(result["metrics"]["llm_calls"], 2)
        self.assertEqual(result["metrics"]["token_usage"]["total_tokens"], 30)
        call = read_json_object(self.batch / "raw_data/zebra" / job["id"] / "calls/0000.record.json")
        self.assertEqual(call["response"]["finish_reason"], "length")
        self.assertEqual(call["response"]["content"], "")
        # The trace was captured at 101, but provider finally recorded at 102.
        # Raw-call and runtime costs must use the same completed measurement.
        self.assertEqual(call["response"]["elapsed_seconds"], 2.0)
        self.assertEqual(result["metrics"]["model_elapsed_seconds"], 4.0)


if __name__ == "__main__":
    unittest.main()
