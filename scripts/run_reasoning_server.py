"""Frozen Zebra/one-stroke task pool; Direct Qwen3.8-Flash, thinking off.

Prepare/preflight never construct a model client. A single process owns derived
snapshots; workers persist checksummed completed jobs before reporting success.
RawCallJournal reuses paid successful calls on an explicit resume.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import sys
import time
import urllib.request

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "src"))
sys.path.insert(0, str(BUNDLE / "scripts"))

from minibench.core.checkpoint import (
    RunLock, atomic_write_json, atomic_write_jsonl, atomic_write_text,
    fingerprint_payload, read_json_object, sha256_file,
)
from run_zebra_history_server import RawCallJournal

AGENT = {"name": "direct", "prompt_version": "v2", "max_format_repairs": 0,
         "final_temperature": 0.0, "trace": "full"}
DRAFT_MAX_TOKENS = 7068
ANSWER_MAX_TOKENS = 1024
LOGICAL_MAX_TOKENS = DRAFT_MAX_TOKENS + ANSWER_MAX_TOKENS
STAGE_POLICY = {
    "id": "qwen_flash_7068_1024_thinking_off_v1", "apply_to": "every_logical_call",
    "logical_max_tokens": LOGICAL_MAX_TOKENS, "draft_max_tokens": DRAFT_MAX_TOKENS,
    "answer_max_tokens": ANSWER_MAX_TOKENS, "enable_thinking": False,
    "finalization_prompt_version": "qwen_flash_answer_reserve_20261014",
}
PROVIDER = {
    "name": "qwen", "model": "qwen3.8-flash",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key_env": "DASHSCOPE_API_KEY", "temperature": 0.0,
    "max_tokens": LOGICAL_MAX_TOKENS, "timeout": 600, "json_mode": True, "max_retries": 0,
    "extra_body": {"enable_thinking": False, "preserve_thinking": False, "stream": False},
}
RESPONSE_POLICY = "completed_invalid_answers_are_scored_v2"
FINAL_SYSTEM_INSTRUCTION = (
    "思考阶段已经结束。你现在必须提交原任务的最终答案。参考已有思考和初步答案，"
    "但要核对候选是否符合原题规则及输出格式。若没有可用候选，"
    "直接依据原题、棋盘和规则快速选一个最有希望的合法走法作为最佳猜测。"
    "只输出符合原任务 schema 的一个 JSON 对象，不得输出分析或留空。"
    "保留并遵守以下原任务说明：\n"
)
FINAL_USER_INSTRUCTION = (
    "Thinking has ended. Return the final answer to the original task as exactly "
    "one JSON object matching its schema. Use the existing reasoning or draft if "
    "helpful; if it contains no usable candidate, use the original task and board "
    "to choose your best legal guess within this answer turn. Do not leave the "
    "answer blank or explain it.\n\nExisting reasoning and partial answer:\n"
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(message: str) -> str:
    key = os.environ.get(PROVIDER["api_key_env"])
    return message.replace(key, "[REDACTED]") if key else message


def source_hash() -> str:
    files = sorted(path for folder in (BUNDLE / "src", BUNDLE / "scripts")
                   for path in folder.rglob("*") if path.is_file()
                   and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"})
    return fingerprint_payload({p.relative_to(BUNDLE).as_posix(): sha256_file(p) for p in files})


def load_plan(batch: Path, *, check_prefixes: bool = False):
    """Load original tasks and deterministic work keys, with no API calls."""
    from minibench.datasets.one_stroke.dataset import load_one_stroke_tasks
    from minibench.datasets.one_stroke.evaluation import plan_one_stroke_work_items
    from minibench.datasets.one_stroke.prompting import ONE_STROKE_MEMORY_MODES
    from minibench.datasets.zebra.dataset import load_zebra_tasks
    from minibench.datasets.zebra.evaluation import MEMORY_MODES, plan_zebra_work_items

    document = read_json_object(batch / "experiment-plan.json")
    if set(document) != {"groups"} or not isinstance(document["groups"], list) or not document["groups"]:
        raise ValueError("experiment-plan.json must contain a nonempty groups list")
    groups, tasks, jobs, inputs = {}, {}, [], {}
    for group in document["groups"]:
        if set(group) != {"id", "family", "task_path", "evaluation"}:
            raise ValueError("each group requires id, family, task_path, evaluation")
        name, family = group["id"], group["family"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in groups:
            raise ValueError("group ids must be unique filename-safe names")
        if family not in {"zebra", "one_stroke"}:
            raise ValueError(f"unsupported family: {family}")
        evaluation = dict(group["evaluation"])
        allowed = {"memory_modes", "input_modes", "prompt_variant", "state_max_tokens",
                   "ack_max_tokens", "final_max_tokens", "state_validation_timeout_ms", "show_progress"}
        if set(evaluation) - allowed:
            raise ValueError(f"unknown evaluation option for {name}")
        # Every logical decision, including ACK/state updates, uses the same
        # explicit physical 7068+1024 split. No old per-phase cap is inherited.
        evaluation.update(state_max_tokens=LOGICAL_MAX_TOKENS, ack_max_tokens=LOGICAL_MAX_TOKENS,
                          final_max_tokens=LOGICAL_MAX_TOKENS, show_progress=False)
        if family == "zebra":
            evaluation.setdefault("memory_modes", list(MEMORY_MODES))
            evaluation.setdefault("state_validation_timeout_ms", 10000)
            if "input_modes" in evaluation or "prompt_variant" in evaluation:
                raise ValueError("Zebra has no input_modes or prompt_variant setting")
        else:
            evaluation.setdefault("memory_modes", list(ONE_STROKE_MEMORY_MODES))
            evaluation.setdefault("input_modes", ["text", "image"])
            evaluation.setdefault("prompt_variant", "baseline")
            if evaluation["prompt_variant"] not in {"baseline", "euler_theorem"}:
                raise ValueError("unknown one-stroke prompt_variant")
            if "state_validation_timeout_ms" in evaluation:
                raise ValueError("one-stroke has no state_validation_timeout_ms setting")
        group = {**group, "evaluation": evaluation}
        groups[name] = group
        path = (batch / group["task_path"]).resolve()
        inputs[Path(os.path.relpath(path, batch)).as_posix()] = sha256_file(path)
        loaded = load_zebra_tasks(path) if family == "zebra" else load_one_stroke_tasks(path)
        if not loaded:
            raise ValueError(f"empty task group: {name}")
        tasks[name] = {task.id: task for task in loaded}
        if family == "zebra":
            pairs = [(task.id, mode) for task, mode in plan_zebra_work_items(loaded, evaluation["memory_modes"])]
        else:
            pairs = list(plan_one_stroke_work_items(loaded, evaluation["memory_modes"], evaluation["input_modes"]))
        for task_id, mode in pairs:
            task = tasks[name][task_id]
            events = (task.clue_turns if family == "zebra" else task.history_events)
            calls = len(events) + 1 if task.capability == "history_memory" else 1
            job = {"id": fingerprint_payload([name, task_id, mode]), "group": name,
                   "family": family, "task_id": task_id, "mode": mode,
                   "logical_calls": calls, "planned_calls": 2 * calls}
            jobs.append(job)
        for task in loaded:
            if family == "one_stroke" and task.image_path is not None:
                image = task.image_path.resolve()
                inputs[Path(os.path.relpath(image, batch)).as_posix()] = sha256_file(image)
                if check_prefixes:
                    from minibench.core.multimodal import ImageAttachment
                    ImageAttachment(path=image).resolved()
            if (check_prefixes and family == "zebra" and task.capability == "history_memory"
                    and "incremental_state_pro" in evaluation["memory_modes"]):
                from minibench.datasets.zebra.state_validation import PrefixStateValidator
                PrefixStateValidator(task, timeout_ms=evaluation["state_validation_timeout_ms"]).preflight_prefixes()
    return groups, tasks, jobs, inputs


def inspect_manifest(batch: Path, *, prepare: bool = False, check_prefixes: bool = False):
    groups, tasks, jobs, inputs = load_plan(batch, check_prefixes=check_prefixes)
    manifest = {"schema_version": 1, "agent": AGENT, "provider": PROVIDER, "stage_policy": STAGE_POLICY,
                "groups": list(groups.values()), "source_sha256": source_hash(),
                "inputs": inputs, "work_plan_sha256": fingerprint_payload({"jobs": jobs})}
    manifest["manifest_sha256"] = fingerprint_payload(manifest)
    path = batch / "manifest.json"
    if prepare:
        if path.exists() or (batch / "work-plan.json").exists():
            raise ValueError("batch already prepared; use --preflight, --run or --resume")
        atomic_write_json(batch / "work-plan.json", {"jobs": jobs})
        atomic_write_json(path, manifest)
    elif read_json_object(path) != manifest or read_json_object(batch / "work-plan.json") != {"jobs": jobs}:
        raise ValueError("frozen source, configuration, inputs or work plan changed")
    return manifest, groups, tasks, jobs


def restore_result(family: str, result: dict):
    if family == "zebra":
        from minibench.datasets.zebra.evaluation import zebra_result_from_dict
        return zebra_result_from_dict(result)
    from minibench.core.one_stroke_checkpoint import one_stroke_result_from_dict
    return one_stroke_result_from_dict(result)


def load_completed(batch: Path, manifest: dict, jobs: list[dict]) -> dict:
    expected = {job["id"]: job for job in jobs}
    completed = {}
    for path in sorted((batch / "jobs").glob("*.json")):
        payload = read_json_object(path)
        checksum = payload.pop("record_sha256", None)
        job = expected.get(path.stem)
        if (checksum != fingerprint_payload(payload) or payload.get("manifest_sha256") != manifest["manifest_sha256"]
                or job is None or payload.get("job") != job):
            raise ValueError(f"invalid completed job: {path.name}")
        result = restore_result(job["family"], payload["result"])
        if job["family"] == "zebra":
            from minibench.datasets.zebra.evaluation import zebra_result_key
            key = zebra_result_key(result)
            expected_mode = job["mode"] or "single"
        else:
            from minibench.datasets.one_stroke.evaluation import one_stroke_result_key
            key, expected_mode = one_stroke_result_key(result), job["mode"]
        if key != (job["task_id"], expected_mode):
            raise ValueError("completed result has an unexpected task/mode")
        completed[job["id"]] = payload["result"]
    return completed


def worker_init() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _physical_payload(original: dict, max_tokens: int) -> dict:
    payload = deepcopy(original)
    for field in ("max_completion_tokens", "thinking_budget", "thinking", "reasoning_effort", "reasoning"):
        payload.pop(field, None)
    payload.update(max_tokens=max_tokens, enable_thinking=False, preserve_thinking=False, stream=False)
    return payload


def build_first_payload(original: dict) -> dict:
    return _physical_payload(original, DRAFT_MAX_TOKENS)


def build_second_payload(original: dict, first) -> dict:
    """Use the 2026-10-14 Qwen answer-reserve prompt and evidence format."""
    payload = _physical_payload(original, ANSWER_MAX_TOKENS)
    systems = [message for message in original["messages"] if message["role"] == "system"]
    instructions = "\n\n".join(message["content"] for message in systems)
    payload["messages"] = [
        {"role": "system", "content": FINAL_SYSTEM_INSTRUCTION + instructions},
        *[message for message in payload["messages"] if message["role"] != "system"],
    ]
    evidence = json.dumps({"original_system_messages": systems,
                           "reasoning": first.reasoning or "", "partial_answer": first.content},
                          ensure_ascii=False, allow_nan=False)
    payload["messages"].append({"role": "user", "content": FINAL_USER_INSTRUCTION + evidence})
    return payload


def two_stage_completion(request, journal: RawCallJournal):
    """Two journaled physical calls return one logical completion to Direct."""
    from minibench.core.metrics import extract_token_usage

    original = json.loads(request.data or b"{}")

    def physical(payload):
        # Headers stay in memory. RawCallJournal saves bodies and endpoint only.
        sent = urllib.request.Request(request.full_url, data=json.dumps(payload).encode("utf-8"),
                                      headers=dict(request.header_items()), method=request.get_method())
        return journal.complete_request_once(sent)

    first_index = journal.index
    first = physical(build_first_payload(original))
    second = physical(build_second_payload(original, first))
    first_usage, second_usage = extract_token_usage(first.usage), extract_token_usage(second.usage)
    usage = None
    if first_usage is not None and second_usage is not None:
        usage = {key: first_usage.get(key, 0) + second_usage.get(key, 0)
                 for key in first_usage.keys() | second_usage.keys()}
    # The physical client already recorded both calls. Runtime reads its delta;
    # the logical return value must not record the combined cost a second time.
    return replace(second, usage=usage,
                   elapsed_seconds=(first.elapsed_seconds or 0) + (second.elapsed_seconds or 0),
                   reasoning="\n\n".join(p for p in (first.reasoning, second.reasoning) if p) or None,
                   metadata={**second.metadata, "answer_finalization": {
                       "attempted": True, "policy": STAGE_POLICY["id"],
                       "first_call_index": first_index, "second_call_index": first_index + 1,
                       "first_finish_reason": first.finish_reason, "second_finish_reason": second.finish_reason,
                       "first_max_tokens": DRAFT_MAX_TOKENS, "second_max_tokens": ANSWER_MAX_TOKENS,
                       "thinking_enabled": False, "finalization_thinking_enabled": False,
                   }})


def observe_completed_answers(agent) -> None:
    """Treat completed model/format failures as observations, without retries.

    This only changes response handling. The exact request, Direct protocol,
    token budget and transport failures retain their original behavior.
    """
    from minibench.core.agent import CompletionResult
    from minibench.core.runtime import StrictJSONObjectError

    client = agent.client
    client.allow_truncated_content = True
    complete_once = client._complete_request_once
    agent_run = agent._run

    def complete_with_empty_observation(request):
        previous = client._completion_traces
        elapsed_before = client.metrics_snapshot()["model_elapsed_seconds"]
        with client.capture_completion_traces() as traces:
            try:
                return complete_once(request)
            except RuntimeError as exc:
                if not traces or not str(exc).startswith("OpenAI-compatible response had empty message content"):
                    raise
                # The provider parsed a complete response and already recorded
                # its usage in finally. Do not count it twice or issue a retry.
                trace = traces[-1]
                return CompletionResult(
                    content="", finish_reason=trace["finish_reason"],
                    usage=trace["usage"] if isinstance(trace["usage"], dict) else None,
                    elapsed_seconds=(client.metrics_snapshot()["model_elapsed_seconds"] - elapsed_before),
                    metadata={"empty_content": True},
                )
            finally:
                if previous is not None:
                    previous.extend(traces)

    def score_invalid_output(callback):
        try:
            return agent_run(callback)
        except StrictJSONObjectError as exc:
            if not isinstance(exc.raw_output, str):
                raise
            return exc.raw_output

    client._complete_request_once = complete_with_empty_observation
    agent._run = score_invalid_output


def run_job(batch: Path, manifest_hash: str, job: dict, task, group: dict) -> dict:
    from minibench.factory.agents import make_agent_from_config
    if job["family"] == "zebra":
        from minibench.datasets.zebra.prompting import ZEBRA_SYSTEM_PROMPT
        system_prompt = ZEBRA_SYSTEM_PROMPT
    else:
        from minibench.datasets.one_stroke.prompting import ONE_STROKE_SYSTEM_PROMPT
        system_prompt = ONE_STROKE_SYSTEM_PROMPT
    agent = make_agent_from_config(AGENT, PROVIDER, system_prompt=system_prompt)
    observe_completed_answers(agent)
    root = batch / "raw_data" / job["group"] / job["id"]
    prior_calls = len(list((root / "calls").glob("*.record.json")))
    journal = RawCallJournal(agent.client, root, task_id=task.id, mode=job["mode"] or "single",
                             treatment=job["group"], planned_calls=job["planned_calls"])
    agent.client._complete_request_once = lambda request: two_stage_completion(request, journal)
    evaluation = dict(group["evaluation"])
    try:
        if job["family"] == "zebra":
            from minibench.datasets.zebra.evaluation import evaluate_zebra_tasks
            if job["mode"] is not None:
                evaluation["memory_modes"] = [job["mode"]]
            results = evaluate_zebra_tasks([task], agent, **evaluation)
        else:
            from minibench.datasets.one_stroke.evaluation import evaluate_one_stroke_tasks
            if job["mode"].startswith("memory:"):
                evaluation["memory_modes"] = [job["mode"].split(":", 1)[1]]
            elif job["mode"].startswith("input:"):
                evaluation["input_modes"] = [job["mode"].split(":", 1)[1]]
            results = evaluate_one_stroke_tasks([task], agent, **evaluation)
        if len(results) != 1 or journal.index != journal.planned_calls:
            raise ValueError("work item produced an unexpected result/call count")
        payload = {"schema_version": 1, "manifest_sha256": manifest_hash, "job": job,
                   "result": asdict(results[0]),
                   "execution": {"prior_call_records": prior_calls, "task_time_scope": "current_attempt",
                                 "response_policy": RESPONSE_POLICY, "stage_policy": STAGE_POLICY["id"]}}
        payload["record_sha256"] = fingerprint_payload(payload)
        atomic_write_json(batch / "jobs" / f"{job['id']}.json", payload)
        journal.progress("completed")
        return payload["result"]
    except BaseException as exc:
        journal.progress("failed", error=clean(f"{type(exc).__name__}: {exc}"))
        raise


def snapshots(batch: Path, groups: dict, jobs: list[dict], completed: dict, status: str) -> None:
    from minibench.datasets.one_stroke.evaluation import summarize_one_stroke
    from minibench.datasets.zebra.evaluation import summarize_zebra
    for name, group in groups.items():
        planned = [job for job in jobs if job["group"] == name]
        raw = [completed[job["id"]] for job in planned if job["id"] in completed]
        results = [restore_result(group["family"], row) for row in raw]
        summary = (summarize_zebra if group["family"] == "zebra" else summarize_one_stroke)(results)
        summary.update(planned_total=len(planned), completed_total=len(results),
                       remaining_total=len(planned) - len(results), run_status=status)
        folder = batch / "groups" / name
        atomic_write_jsonl(folder / "predictions.jsonl", raw)
        atomic_write_json(folder / "results.json", summary)
        atomic_write_text(folder / "summary.txt", json.dumps({
            "group": name, "status": status, "completed": len(results), "planned": len(planned),
            **summary["metrics"]}, ensure_ascii=False, indent=2) + "\n")


def choose_jobs(jobs: list[dict], tasks: dict, completed: dict, *, smoke: bool, max_new: int | None):
    selected = jobs
    if smoke:
        seen, selected = set(), []
        for job in jobs:
            task = tasks[job["group"]][job["task_id"]]
            key = job["group"], job["mode"], getattr(task, "rule_mode", None)
            if key not in seen:
                selected.append(job)
                seen.add(key)
    pending = [job for job in selected if job["id"] not in completed]
    return pending if max_new is None else pending[:max_new]


def run(batch: Path, *, resume: bool, workers: int = 32, smoke: bool = False,
        max_new: int | None = None) -> int:
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("workers must be from 1 to 32 (one global pool)")
    if max_new is not None and (type(max_new) is not int or max_new < 1):
        raise ValueError("max-new must be positive")
    with RunLock(batch, lock_name=".reasoning.lock"):
        manifest, groups, tasks, jobs = inspect_manifest(batch)
        if not resume and ((batch / "status.json").exists() or any((batch / "jobs").glob("*.json"))
                           or (batch / "raw_data").exists()):
            raise ValueError("batch was already started; use --resume explicitly")
        completed = load_completed(batch, manifest, jobs)
        selected = choose_jobs(jobs, tasks, completed, smoke=smoke, max_new=max_new)
        if selected and not os.environ.get(PROVIDER["api_key_env"]):
            raise ValueError("DASHSCOPE_API_KEY is missing; no requests sent")
        selection = choose_jobs(jobs, tasks, {}, smoke=smoke, max_new=None)
        atomic_write_json(batch / "selection.json", {
            "mode": "smoke" if smoke else "full", "max_new": max_new,
            "selected_job_ids": [job["id"] for job in selection],
            "selected_planned_calls": sum(job["planned_calls"] for job in selection),
            "selected_logical_calls": sum(job["logical_calls"] for job in selection),
            "pending_job_ids": [job["id"] for job in selected],
        })
        failures, futures = [], {}
        started = now()

        def status(state: str):
            atomic_write_json(batch / "status.json", {
                "status": state, "started_at": started, "updated_at": now(), "workers": workers,
                "planned_total": len(jobs), "completed_total": len(completed),
                "selected_job_ids": [job["id"] for job in selection],
                "selected_planned_calls": sum(job["planned_calls"] for job in selection),
                "selected_logical_calls": sum(job["logical_calls"] for job in selection),
                "selected_new": len(selected), "active_jobs": list(futures.values()), "failures": failures,
            })

        status("running")
        snapshots(batch, groups, jobs, completed, "running")
        last_snapshot = time.monotonic()
        pending = iter(selected)
        stopping = False
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=worker_init) as pool:
            while True:
                try:
                    if not stopping:
                        while len(futures) < workers:
                            job = next(pending, None)
                            if job is None:
                                break
                            future = pool.submit(run_job, batch, manifest["manifest_sha256"], job,
                                                 tasks[job["group"]][job["task_id"]], groups[job["group"]])
                            futures[future] = job
                    if not futures:
                        break
                    ready, _ = wait(futures, timeout=3, return_when=FIRST_COMPLETED)
                    changed = False
                    for future in ready:
                        job = futures.pop(future)
                        try:
                            completed[job["id"]] = future.result()
                            changed = True
                        except BaseException as exc:
                            failures.append({"job": job, "error": clean(f"{type(exc).__name__}: {exc}")})
                            stopping = True
                    status("draining" if stopping else "running")
                    if changed:
                        # Completed job JSON is already durable. Throttle large
                        # derived snapshots and paired bootstrap summaries.
                        if time.monotonic() - last_snapshot >= 30:
                            snapshots(batch, groups, jobs, completed, "draining" if stopping else "running")
                            last_snapshot = time.monotonic()
                        print(f"[{now()}] completed {len(completed)}/{len(jobs)}; active {len(futures)}/{workers}", flush=True)
                except (Exception, KeyboardInterrupt) as exc:
                    failures.append({"error": clean(f"{type(exc).__name__}: {exc}")})
                    stopping = True
                    status("draining")
        # Also recover a worker result persisted immediately before its process
        # failed to deliver the successful return value.
        completed = load_completed(batch, manifest, jobs)
        state = "interrupted" if failures else "completed" if len(completed) == len(jobs) else "paused"
        snapshots(batch, groups, jobs, completed, state)
        status(state)
        return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "preflight", "run", "resume"):
        action.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-new", type=int)
    args = parser.parse_args()
    def drain_on_termination(signum, frame):
        raise KeyboardInterrupt("termination requested; draining active requests")
    signal.signal(signal.SIGTERM, drain_on_termination)
    batch = args.batch.resolve()
    if args.prepare or args.preflight:
        manifest, _, _, jobs = inspect_manifest(batch, prepare=args.prepare, check_prefixes=True)
        print(json.dumps({"planned_total": len(jobs), "planned_calls": sum(j["planned_calls"] for j in jobs),
                          "logical_calls": sum(j["logical_calls"] for j in jobs),
                          "manifest_sha256": manifest["manifest_sha256"], "api_calls": 0}))
        return 0
    return run(batch, resume=args.resume, workers=args.workers, smoke=args.smoke, max_new=args.max_new)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(clean(f"{type(exc).__name__}: {exc}"), file=sys.stderr)
        raise SystemExit(1)
