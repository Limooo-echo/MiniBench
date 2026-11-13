"""Offline audit of run_reasoning_server artifacts; never sends model requests.

Only audit.json is written. Model mistakes, invalid answer schemas, gold
exclusions and length truncation are observations, not pipeline failures.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from minibench.core.checkpoint import atomic_write_json, fingerprint_payload
from minibench.core.metrics import extract_token_usage, summarize_metrics, summarize_observations


EXPECTED_GROUPS = {
    # instances, logical calls, physical HTTP requests
    "zebra_direct": (100, 100, 200), "zebra_rules": (200, 200, 400),
    "zebra_history": (300, 3234, 6468), "one_stroke_direct": (100, 100, 200),
    "one_stroke_euler_theorem": (100, 100, 200), "one_stroke_history": (200, 2198, 4396),
    "one_stroke_multimodal": (200, 200, 400),
}
HISTORY_SCOPE_GROUPS = {"one_stroke_history": (200, 2198, 4396)}
SCOPES = ("all", "one-stroke-history")
TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(batch: Path, relative: str) -> Path:
    target = (batch / relative).resolve()
    if not target.is_relative_to(batch):
        raise ValueError("artifact path escapes batch directory")
    return target


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def equivalent(left: Any, right: Any) -> bool:
    if finite(left) and finite(right):
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-5)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equivalent(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a, b) for a, b in zip(left, right))
    return left == right


def mean(values: list[Any]) -> float | None:
    observed = [float(v) for v in values if finite(v)]
    return sum(observed) / len(observed) if observed else None


def image_count(request: dict) -> int:
    return len(image_parts(request))


def image_parts(request: dict) -> list:
    return [part for message in request.get("messages", [])
               if isinstance(message, dict) and isinstance(message.get("content"), list)
               for part in message["content"]
               if isinstance(part, dict) and part.get("type") in {"image_url", "input_image"}]


def draft_evidence(text: Any) -> dict | None:
    """Read the trailing JSON evidence without depending on the runner builder."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            continue
        if (isinstance(value, dict) and not text[end:].strip()
                and {"original_system_messages", "reasoning", "partial_answer"} <= value.keys()):
            return value
    return None


class Audit:
    def __init__(self, batch: Path):
        self.batch = batch
        self.errors: list[dict] = []
        self.warnings: list[dict] = []
        self.history_tasks: dict[tuple[str, str], Any] = {}

    def check(self, condition: bool, code: str, **context) -> None:
        if not condition:
            self.errors.append({"code": code, **context})

    def signed(self, value: dict, field: str, **context) -> None:
        body = {k: v for k, v in value.items() if k != field}
        self.check(value.get(field) == fingerprint_payload(body), "checksum_mismatch", field=field, **context)

    def raw_job(self, job: dict, result: dict) -> dict:
        group, job_id = job["group"], job["id"]
        context = {"group": group, "job": job_id}
        folder = inside(self.batch, f"raw_data/{group}/{job_id}")
        metadata = read_json(folder / "metadata.json")
        self.check(metadata.get("task_id") == job["task_id"] and metadata.get("planned_calls") == job["planned_calls"],
                   "raw_metadata_mismatch", **context)
        calls = folder / "calls"
        requests = sorted(calls.glob("*.request.json"))
        expected_stems = {f"{index:04d}" for index in range(job["planned_calls"])}
        actual_stems = {p.name.removesuffix(".request.json") for p in requests}
        self.check(actual_stems == expected_stems, "raw_call_count_mismatch", **context)
        self.check({p.name.removesuffix(".record.json") for p in calls.glob("*.record.json")} == expected_stems,
                   "call_record_count_mismatch", **context)
        counts = Counter(requests=0, responses=0, usage_complete=0, length_truncated=0,
                         image_attachments=0, calls_with_images=0, elapsed_observed=0,
                         original_elapsed_unknown=0, request_policy_verified=0,
                         thinking_disabled=0, expected_model_requests=0, thinking_budget_absent=0,
                         draft_calls=0, answer_calls=0, verified_stage_pairs=0)
        tokens: Counter = Counter()
        elapsed = 0.0
        response_models: Counter = Counter()
        payloads, completions = {}, {}
        for request_path in requests:
            stem = request_path.name.removesuffix(".request.json")
            call_context = {**context, "call": stem}
            counts["requests"] += 1
            try:
                request = read_json(request_path)
                payloads[int(stem)] = request
                draft_stage = int(stem) % 2 == 0
                counts["draft_calls" if draft_stage else "answer_calls"] += 1
                request_raw = (calls / f"{stem}.request.raw").read_bytes()
                self.check(json.loads(request_raw) == request, "request_json_raw_mismatch", **call_context)
                valid_policy = (request.get("model") == "qwen3.8-flash"
                                and request.get("enable_thinking") is False
                                and "thinking_budget" not in request
                                and request.get("max_tokens") == (7068 if draft_stage else 1024)
                                and request.get("stream", False) is False)
                self.check(valid_policy, "request_policy_mismatch", **call_context)
                counts["request_policy_verified"] += int(valid_policy)
                counts["thinking_disabled"] += request.get("enable_thinking") is False
                counts["expected_model_requests"] += request.get("model") == "qwen3.8-flash"
                counts["thinking_budget_absent"] += "thinking_budget" not in request
                images = image_count(request)
                counts["image_attachments"] += images
                counts["calls_with_images"] += int(images > 0)
                expected_images = 1 if job.get("mode") == "input:image" else 0
                self.check(images == expected_images, "image_attachment_count_mismatch", expected=expected_images,
                           actual=images, **call_context)
                record = read_json(calls / f"{stem}.record.json")
                self.signed(record, "record_sha256", **call_context)
                self.check(record.get("status") == "completed", "incomplete_call_record", **call_context)
                self.check(record.get("request_sha256") == fingerprint_payload({
                    "endpoint": record.get("endpoint"), "payload": request}), "request_checksum_mismatch", **call_context)
                raw_response = (calls / f"{stem}.response.raw").read_bytes()
                response = json.loads(raw_response)
                self.check(record.get("response_raw_sha256") == hashlib.sha256(raw_response).hexdigest(),
                           "response_checksum_mismatch", **call_context)
                self.check(response == read_json(calls / f"{stem}.response.json"), "response_json_raw_mismatch", **call_context)
                counts["responses"] += 1
                completion = record["response"]
                completions[int(stem)] = completion
                usage = response.get("usage")
                self.check(completion.get("usage") == usage, "response_usage_mismatch", **call_context)
                complete_usage = (isinstance(usage, dict)
                                  and all(type(usage.get(k)) is int and usage[k] >= 0 for k in TOKEN_KEYS))
                counts["usage_complete"] += int(complete_usage)
                self.check(complete_usage, "missing_or_invalid_token_usage", **call_context)
                normalized = extract_token_usage(usage)
                if normalized is not None:
                    tokens.update(normalized)
                choices = response.get("choices") or []
                choice = choices[0] if choices else {}
                self.check(bool(choices), "missing_response_choice", **call_context)
                counts["length_truncated"] += choice.get("finish_reason") == "length"
                self.check(completion.get("finish_reason") == choice.get("finish_reason"),
                           "finish_reason_mismatch", **call_context)
                content = (choice.get("message") or {}).get("content")
                if isinstance(content, str):
                    self.check(completion.get("content") == content, "response_content_mismatch", **call_context)
                response_models[str(response.get("model"))] += 1
                duration = completion.get("elapsed_seconds")
                if finite(duration) and duration >= 0:
                    elapsed += duration
                    counts["elapsed_observed"] += 1
                else:
                    self.check(False, "missing_call_elapsed_seconds", **call_context)
                counts["original_elapsed_unknown"] += record.get("original_elapsed_unknown") is True
                if record.get("original_elapsed_unknown") is True:
                    self.warnings.append({"code": "original_call_time_unavailable", **call_context})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # Never echo raw request/response text or model content into diagnostics.
                self.check(False, "raw_call_unreadable", exception=type(exc).__name__, **call_context)
        for logical in range(job["logical_calls"]):
            first, second = payloads.get(2 * logical), payloads.get(2 * logical + 1)
            completion = completions.get(2 * logical)
            pair_context = {**context, "logical_call": logical}
            if first is None or second is None or completion is None:
                self.check(False, "incomplete_stage_pair", **pair_context)
                continue
            original = first.get("messages") or []
            messages = second.get("messages") or []
            context_ok = (len(messages) >= 2 and messages[0].get("role") == "system"
                          and messages[-1].get("role") == "user"
                          and messages[1:-1] == [m for m in original if m.get("role") != "system"])
            evidence = draft_evidence(messages[-1].get("content")) if messages else None
            evidence_ok = (evidence is not None
                           and evidence["original_system_messages"] == [m for m in original if m.get("role") == "system"]
                           and evidence["partial_answer"] == completion.get("content")
                           and evidence["reasoning"] == (completion.get("reasoning") or ""))
            images_ok = image_parts(first) == image_parts(second)
            self.check(context_ok, "second_stage_original_context_mismatch", **pair_context)
            self.check(evidence_ok, "second_stage_draft_evidence_mismatch", **pair_context)
            self.check(images_ok, "second_stage_image_mismatch", **pair_context)
            counts["verified_stage_pairs"] += int(context_ok and evidence_ok and images_ok)
        metrics = result.get("metrics") or {}
        if job["family"] == "one_stroke" and str(job.get("mode", "")).startswith("memory:"):
            final = completions.get(job["planned_calls"] - 1)
            self.check(final is not None and result.get("raw_output") == final.get("content"),
                       "history_final_output_evidence_mismatch", **context)
        self.check(metrics.get("llm_calls") == counts["requests"], "result_call_count_mismatch", **context)
        for key in TOKEN_KEYS:
            self.check((metrics.get("token_usage") or {}).get(key) == tokens[key],
                       "result_token_total_mismatch", metric=key, **context)
        self.check(equivalent(metrics.get("model_elapsed_seconds"), elapsed), "result_model_time_mismatch", **context)
        task_time = metrics.get("task_elapsed_seconds")
        self.check(finite(task_time) and task_time >= 0, "missing_task_elapsed_seconds", **context)
        self.check(metrics.get("usage_missing_calls") == 0 and metrics.get("usage_available") is True,
                   "result_usage_coverage_mismatch", **context)
        return {**dict(counts), "token_usage": dict(tokens), "model_elapsed_seconds": elapsed,
                "response_models": dict(response_models)}

    def observations(self, job: dict, result: dict) -> dict:
        context = {"group": job["group"], "job": job["id"]}
        self.check(isinstance(result.get("success"), bool), "missing_accuracy_observation", **context)
        self.check("is_legal" in result, "missing_legality_field", **context)
        structured_zebra = job["family"] == "zebra" and result.get("memory_mode") in {
            "incremental_state", "incremental_state_pro"}
        state_history = job["family"] == "one_stroke" and result.get("memory_mode") == "incremental_state"
        history = job["family"] == "one_stroke" and result.get("memory_mode") in {
            "incremental_state", "step_history_only"}
        out = {"gold_steps_expected": job["logical_calls"] - 1 if structured_zebra else 0,
               "gold_steps_recorded": 0, "gold_steps_observed": 0, "gold_excluded_steps": 0,
               "gold_schema_unobservable_steps": 0, "history_steps_expected": job["logical_calls"] - 1 if state_history else 0,
               "history_steps_recorded": 0, "history_legality_observed_steps": 0,
               "history_final_legality_expected": int(history), "history_final_legality_verified": 0,
               "history_final_legality_observed": 0, "history_final_legality_unobservable": 0}
        if job["family"] == "zebra":
            self.check(finite(result.get("cell_accuracy")), "missing_cell_accuracy", **context)
            if result.get("is_legal") is None:
                self.check(result.get("parsed") is False, "unexplained_missing_zebra_legality", **context)
        elif history:
            from minibench.datasets.one_stroke.evaluation import (
                ONE_STROKE_LEGALITY_SEMANTICS, score_one_stroke_history_legality)
            self.check(result.get("legality_semantics") == ONE_STROKE_LEGALITY_SEMANTICS,
                       "history_legality_semantics_mismatch", **context)
            task = self.history_tasks.get((job["group"], job.get("task_id")))
            self.check(task is not None, "missing_history_task_for_legality", **context)
            if task is not None:
                expected_legal, expected_reasons = score_one_stroke_history_legality(task, result.get("raw_output"))
                matches = result.get("is_legal") is expected_legal
                self.check(matches, "history_final_legality_mismatch", **context)
                self.check(result.get("legality_reasons") == expected_reasons,
                           "history_legality_reasons_mismatch", **context)
                out["history_final_legality_verified"] = int(matches)
                out["history_final_legality_observed"] = int(expected_legal is not None)
                out["history_final_legality_unobservable"] = int(expected_legal is None)
        else:
            self.check(result.get("is_legal") is None, "inapplicable_legality_populated", **context)
        if job["family"] == "one_stroke" and not state_history:
            self.check(result.get("history_process_score") is None and not result.get("history_step_audits"),
                       "inapplicable_history_process_populated", **context)
        if structured_zebra:
            steps = [entry for entry in result.get("history_trace", []) if entry.get("phase") == "intermediate"]
            out["gold_steps_recorded"] = len(steps)
            self.check(len(steps) == out["gold_steps_expected"], "missing_gold_audit_steps", **context)
            for step in steps:
                audit = step.get("elimination_audit")
                self.check("elimination_audit" in step, "missing_gold_audit_field", **context)
                if isinstance(audit, dict):
                    out["gold_steps_observed"] += 1
                    out["gold_excluded_steps"] += audit.get("gold_excluded") is True
                elif step.get("schema_status") == "invalid":
                    out["gold_schema_unobservable_steps"] += 1
                else:
                    self.check(False, "unexplained_missing_gold_audit", **context)
        if state_history:
            steps = result.get("history_step_audits") or []
            out["history_steps_recorded"] = len(steps)
            out["history_legality_observed_steps"] = sum(isinstance(s.get("is_legal"), bool) for s in steps)
            self.check(len(steps) == out["history_steps_expected"], "missing_history_state_audits", **context)
            self.check(all("is_legal" in s and isinstance(s.get("state_exact"), bool) for s in steps),
                       "missing_history_audit_fields", **context)
            expected_process = sum(s.get("state_exact") is True for s in steps) / len(steps) if steps else None
            self.check(equivalent(result.get("history_process_score"), expected_process),
                       "history_process_score_mismatch", **context)
        image = result.get("input_mode") == "image"
        if image:
            self.check(isinstance(result.get("graph_transcription_exact"), bool), "missing_image_recognition", **context)
        return out


def audit_run(batch: Path, *, mode: str = "full", scope: str = "all") -> dict:
    if scope not in SCOPES or mode not in {"smoke", "full"}:
        raise ValueError("unknown audit scope or mode")
    expected_groups = EXPECTED_GROUPS if scope == "all" else HISTORY_SCOPE_GROUPS
    batch = batch.resolve()
    audit = Audit(batch)
    manifest = read_json(batch / "manifest.json")
    plan = read_json(batch / "work-plan.json")
    status = read_json(batch / "status.json")
    audit.signed(manifest, "manifest_sha256")
    agent, provider = manifest.get("agent") or {}, manifest.get("provider") or {}
    audit.check(agent.get("name") == "direct" and agent.get("max_format_repairs") == 0,
                "agent_policy_mismatch")
    audit.check(provider.get("model") == "qwen3.8-flash" and provider.get("max_retries") == 0
                and (provider.get("extra_body") or {}).get("enable_thinking") is False,
                "provider_policy_mismatch")
    policy = manifest.get("stage_policy") or {}
    expected_policy = {"logical_max_tokens": 8092, "draft_max_tokens": 7068, "answer_max_tokens": 1024,
                       "enable_thinking": False, "apply_to": "every_logical_call",
                       "finalization_prompt_version": "qwen_flash_answer_reserve_20261014"}
    audit.check(all(policy.get(key) == value for key, value in expected_policy.items()), "two_stage_policy_mismatch")
    # The plan file itself is frozen, independently of the experiment outputs.
    audit.check(manifest.get("work_plan_sha256") in {digest(batch / "work-plan.json"), fingerprint_payload(plan)},
                "work_plan_checksum_mismatch")
    verified_inputs = {}
    for relative, expected in manifest.get("inputs", {}).items():
        target = (batch / relative).resolve()
        allowed = (target.is_relative_to(batch) or target.is_relative_to((batch.parent / "bundle" / "data").resolve()))
        if not allowed or target.suffix not in {".jsonl", ".png"}:
            audit.check(False, "unexpected_input_path", path=relative)
            continue
        matches = digest(target) == expected
        audit.check(matches, "input_checksum_mismatch", path=relative)
        if matches:
            verified_inputs[relative] = target
    jobs = plan["jobs"]
    for job in jobs:
        audit.check(type(job.get("logical_calls")) is int and job["logical_calls"] > 0
                    and job.get("planned_calls") == 2 * job["logical_calls"],
                    "logical_physical_call_plan_mismatch", job=job.get("id"))
    by_id = {job["id"]: job for job in jobs}
    audit.check(len(by_id) == len(jobs), "duplicate_planned_job_ids")
    work_keys = {(j["group"], j["task_id"], j.get("mode")) for j in jobs}
    audit.check(len(work_keys) == len(jobs), "duplicate_planned_work_keys")
    declared_groups = {g["id"] for g in manifest["groups"]}
    audit.check(declared_groups == set(expected_groups) and {j["group"] for j in jobs} == set(expected_groups),
                "formal_group_coverage_mismatch")
    for group, (instances, logical_calls, calls) in expected_groups.items():
        subset = [j for j in jobs if j["group"] == group]
        audit.check(len(subset) == instances and sum(j["planned_calls"] for j in subset) == calls
                    and sum(j.get("logical_calls", 0) for j in subset) == logical_calls,
                    "formal_group_plan_mismatch", group=group, expected_instances=instances,
                    expected_logical_calls=logical_calls, expected_physical_calls=calls)
    # Reconstruct the actual residual graph from the frozen, hashed input. Never
    # infer legality from the final success flag or from intermediate state scores.
    for group in manifest["groups"]:
        history_jobs = [j for j in jobs if j["group"] == group["id"] and j["family"] == "one_stroke"
                        and str(j.get("mode", "")).startswith("memory:")]
        if not history_jobs and not (scope == "one-stroke-history" and group["id"] == "one_stroke_history"):
            continue
        path = verified_inputs.get(group.get("task_path"))
        audit.check(path is not None, "missing_verified_history_dataset", group=group["id"])
        if path is None:
            continue
        from minibench.datasets.one_stroke.dataset import load_one_stroke_tasks
        tasks = load_one_stroke_tasks(path)
        task_by_id = {task.id: task for task in tasks}
        audit.check(len(tasks) == len(task_by_id) and all(task.capability == "history_memory" for task in tasks),
                    "history_dataset_mismatch", group=group["id"])
        audit.history_tasks.update({(group["id"], task.id): task for task in tasks})
        expected_modes = {"memory:incremental_state", "memory:step_history_only"}
        audit.check({j.get("mode") for j in history_jobs} == expected_modes,
                    "history_mode_coverage_mismatch", group=group["id"])
        for memory_mode in expected_modes:
            subset = [j for j in history_jobs if j.get("mode") == memory_mode]
            audit.check({j["task_id"] for j in subset} == set(task_by_id) and len(subset) == len(tasks),
                        "history_task_coverage_mismatch", group=group["id"], mode=memory_mode)
        for job in history_jobs:
            task = task_by_id.get(job["task_id"])
            audit.check(task is not None and job["logical_calls"] == len(task.history_events) + 1,
                        "history_logical_call_plan_mismatch", group=group["id"], job=job["id"])
    selection = read_json(batch / "selection.json") if (batch / "selection.json").exists() else status
    expected_ids = set(by_id) if mode == "full" else set(selection.get("selected_job_ids") or [])
    if mode == "smoke":
        audit.check(bool(expected_ids), "missing_smoke_selection")
        audit.check(expected_ids <= set(by_id), "unknown_smoke_job")
    rows, completed_ids, raw_totals, state_totals = defaultdict(list), set(), defaultdict(Counter), defaultdict(Counter)
    for path in sorted((batch / "jobs").glob("*.json")):
        job_id = path.stem
        try:
            wrapper = read_json(path)
            audit.signed(wrapper, "record_sha256", job=job_id)
            audit.check(wrapper.get("manifest_sha256") == manifest.get("manifest_sha256"),
                        "job_manifest_mismatch", job=job_id)
            audit.check(job_id in by_id, "unknown_completed_job", job=job_id)
            if job_id not in by_id:
                continue
            job = by_id[job_id]
            audit.check(wrapper.get("job") == job, "job_plan_mismatch", job=job_id)
            result = wrapper["result"]
            audit.check(result.get("task_id") == job["task_id"], "result_task_mismatch", job=job_id)
            result_mode = result.get("memory_mode")
            if job["family"] == "one_stroke":
                result_mode = (f"memory:{result_mode}" if result_mode else
                               f"input:{result['input_mode']}" if result.get("input_mode") else "direct")
            audit.check(result_mode == job.get("mode"), "result_mode_mismatch", job=job_id)
            completed_ids.add(job_id)
            group = job["group"]
            rows[group].append(result)
            state_totals[group].update(audit.observations(job, result))
            raw = audit.raw_job(job, result)
            raw_totals[group].update({k: v for k, v in raw.items() if finite(v)})
            for key, value in raw["token_usage"].items():
                raw_totals[group][key] += value
        except (OSError, ValueError, KeyError, TypeError) as exc:
            audit.check(False, "job_artifacts_unreadable", job=job_id, exception=type(exc).__name__)
    audit.check(expected_ids <= completed_ids, "selected_jobs_incomplete", missing=len(expected_ids - completed_ids))
    if mode == "full":
        audit.check(completed_ids == set(by_id), "full_instance_count_mismatch")
        audit.check(status.get("status") == "completed", "full_status_not_completed")
    else:
        audit.check(status.get("status") in {"paused", "completed"}, "smoke_status_not_finished")
    audit.check(status.get("completed_total") == len(completed_ids), "status_completed_count_mismatch")
    failures = status.get("failures") or []
    audit.check(not failures, "worker_failures", count=len(failures))
    audit.check(not status.get("active_jobs"), "workers_still_active")
    groups = []
    for group in sorted(declared_groups):
        results = rows[group]
        metrics = summarize_metrics(results)
        group_path = inside(batch, f"groups/{group}")
        if results:
            try:
                predictions = [json.loads(line) for line in (group_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                audit.check(Counter(map(fingerprint_payload, predictions)) == Counter(map(fingerprint_payload, results)),
                            "group_predictions_mismatch", group=group)
                saved = read_json(group_path / "results.json")
                audit.check(equivalent(saved.get("metrics"), metrics), "group_summary_metrics_mismatch", group=group)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                audit.check(False, "group_outputs_unreadable", group=group, exception=type(exc).__name__)
        group_jobs = [j for j in jobs if j["group"] == group]
        modes = sorted({r.get("memory_mode") or r.get("input_mode") or "direct" for r in results})
        groups.append({
            "group": group, "planned": len(group_jobs), "selected": sum(j["id"] in expected_ids for j in group_jobs),
            "completed": len(results), "errors": sum(e.get("group") == group for e in audit.errors),
            "planned_model_calls": sum(j["planned_calls"] for j in group_jobs),
            "planned_logical_calls": sum(j.get("logical_calls", 0) for j in group_jobs),
            "planned_physical_calls": sum(j["planned_calls"] for j in group_jobs),
            **metrics["observations"], "cell_accuracy": mean([r.get("cell_accuracy") for r in results]),
            "history_process_score": mean([r.get("history_process_score") for r in results]),
            "legality_semantics": sorted({r["legality_semantics"] for r in results if r.get("legality_semantics")}),
            "costs": metrics["observed_costs"], "raw": dict(raw_totals[group]), "state_audits": dict(state_totals[group]),
            "raw_original_time_coverage": ((raw_totals[group]["elapsed_observed"] - raw_totals[group]["original_elapsed_unknown"])
                                           / raw_totals[group]["requests"] if raw_totals[group]["requests"] else None),
            "by_mode": {m: summarize_observations([r for r in results
                        if (r.get("memory_mode") or r.get("input_mode") or "direct") == m]) for m in modes},
        })
    return {"schema_version": 3, "mode": mode, "scope": scope, "passed": not audit.errors,
            "planned": len(jobs), "planned_model_calls": sum(j["planned_calls"] for j in jobs),
            "planned_logical_calls": sum(j.get("logical_calls", 0) for j in jobs),
            "planned_physical_calls": sum(j["planned_calls"] for j in jobs),
            "selected": len(expected_ids), "completed": len(completed_ids),
            "raw_calls": sum(raw_totals[g]["requests"] for g in raw_totals),
            "verified_logical_pairs": sum(raw_totals[g]["verified_stage_pairs"] for g in raw_totals),
            "groups": groups, "errors": audit.errors, "warnings": audit.warnings,
            "interpretation": "Accuracy failures, illegal states, gold exclusions and length truncation are model outcomes. "
                              "Null means inapplicable or unobserved; coverage/counts distinguish these. "
                              "Tokens/model time include both physical stages; history steps use logical calls. "
                              "One-stroke history legality is independently rescored from the final continuation and original residual graph. "
                              "Task time measures current attempts, not batch wall time."}


def matrix(report: dict) -> str:
    def show(value):
        return "null" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)
    lines = ["group planned selected completed errors accuracy legality(n) cell/history image(n) conditional(n) logical_pairs/physical_calls tokens time_coverage"]
    for group in report.get("groups", []):
        lines.append(" ".join(map(str, [group["group"], group["planned"], group["selected"], group["completed"], group["errors"],
            show(group["accuracy"]), f"{show(group['legality_rate'])}({group['legality_observed']})",
            f"{show(group['cell_accuracy'])}/{show(group['history_process_score'])}",
            f"{show(group['image_recognition_accuracy'])}({group['image_recognition_observed']})",
            f"{show(group['accuracy_given_correct_recognition'])}({group['correct_recognition_scored']})",
            f"{group['raw'].get('verified_stage_pairs', 0)}/{group['raw'].get('requests', 0)}", show(group["costs"]["total_tokens"]["observed_total"]),
            show(group["costs"]["task_elapsed_seconds"]["coverage"])])))
    lines.append(f"passed={report['passed']} completed={report.get('completed')} raw_calls={report.get('raw_calls')} errors={len(report['errors'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--scope", choices=SCOPES, default="all",
                        help="all requires seven formal groups; one-stroke-history explicitly requires only the 200 history instances")
    args = parser.parse_args(argv)
    batch = args.batch.resolve()
    if not batch.is_dir():
        parser.error("batch must be an existing directory")
    try:
        report = audit_run(batch, mode=args.mode, scope=args.scope)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = {"schema_version": 3, "mode": args.mode, "scope": args.scope, "passed": False, "groups": [],
                  "errors": [{"code": "batch_artifacts_unreadable", "exception": type(exc).__name__}]}
    target = batch / "audit.json"
    if target.is_symlink():
        parser.error("audit.json must not be a symlink")
    atomic_write_json(target, report)
    print(matrix(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
