"""Crash-safe checkpoint primitives and unified resumable run manager.

``predictions.jsonl`` is the authoritative progress record. It is replaced
atomically after every completed work item, so a stale ``run_state.json`` can
always be reconstructed without repeating a durable model call.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import yaml

from minibench.core.task import BenchmarkTask, WorkKey

MANIFEST_SCHEMA_VERSION = 2
STATE_SCHEMA_VERSION = 2
CORE_ARTIFACTS = frozenset(
    {
        "manifest.json",
        "resolved_config.yaml",
        "predictions.jsonl",
        "results.json",
        "summary.txt",
        "run_state.json",
    }
)


class RunLockedError(RuntimeError):
    """Raised when another process currently owns an experiment run."""


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def plain_value(value: Any) -> Any:
    """Convert Path/tuple structures into plain JSON/YAML-safe objects."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_value(item) for item in value]
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize *value* deterministically for hashing."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def fingerprint_payload(value: Any) -> str:
    """Return the SHA-256 digest of a JSON-compatible value."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it all at once."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    """Atomically replace a UTF-8 text file from a same-directory temporary."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        finally:
            raise


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Atomically write a consistently formatted JSON document."""
    atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def atomic_write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Atomically write a JSON Lines snapshot."""
    lines = [
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, allow_nan=False)
        for row in rows
    ]
    atomic_write_text(path, "".join(f"{line}\n" for line in lines))


def read_json_object(path: str | Path) -> dict[str, Any]:
    """Read a JSON object and reject other top-level shapes."""
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def read_jsonl_objects(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file and reject malformed or non-object records."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


class RunLock:
    """Non-blocking cross-platform advisory lock held for a runner lifetime."""

    def __init__(
        self,
        directory: str | Path,
        *,
        lock_name: str = ".run.lock",
    ) -> None:
        if (
            not lock_name
            or lock_name in {".", ".."}
            or Path(lock_name).is_absolute()
            or Path(lock_name).name != lock_name
            or "/" in lock_name
            or "\\" in lock_name
        ):
            raise ValueError("lock_name must be a single file name")
        self.path = Path(directory) / lock_name
        self._handle: Any | None = None

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            handle.close()
            raise RunLockedError(f"Run is already locked: {self.path.parent}") from exc
        self._handle = handle
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _fsync_directory(path: Path) -> None:
    """Best-effort parent fsync on platforms that support directory handles."""
    if os.name == "nt":
        return
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY)
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        if descriptor is not None:
            os.close(descriptor)


# ---------------------------------------------------------------------------
# Unified run naming, fingerprinting, manifest & resumable checkpoint engine
# ---------------------------------------------------------------------------


def validate_run_name(
    run_name: str | None,
    *,
    on_existing: str,
    default_prefix: str = "run",
) -> str:
    if on_existing not in {"error", "resume"}:
        raise ValueError("run.on_existing must be error or resume")
    if run_name is not None and (not isinstance(run_name, str) or not run_name.strip()):
        raise ValueError("run.run_name must be a non-empty string or null")
    if isinstance(run_name, str) and (
        run_name in {".", ".."}
        or Path(run_name).is_absolute()
        or Path(run_name).name != run_name
        or "/" in run_name
        or "\\" in run_name
    ):
        raise ValueError("run.run_name must be a single directory name")
    if on_existing == "resume" and run_name is None:
        raise ValueError("run.run_name is required when run.on_existing=resume")
    if run_name:
        return run_name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    return f"{default_prefix}-{stamp}"


def sidecar_lock_name(family: str, run_name: str) -> str:
    digest = hashlib.sha256(f"{family}:{run_name}".encode("utf-8")).hexdigest()[:16]
    return f".minibench-lock-{digest}"


def git_metadata(repository_root: Path) -> dict[str, Any]:
    """Capture Git commit/dirty status without making Git availability fatal."""
    try:
        head = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repository_root), "status", "--porcelain=v1"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {
            "head": None,
            "dirty": None,
            "changed_entries": None,
            "status_sha256": None,
        }
    entries = [line for line in status.splitlines() if line]
    return {
        "head": head or None,
        "dirty": bool(entries),
        "changed_entries": len(entries),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


def resolve_model_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build credential-free identity for either a prediction file or a model."""
    agent_config = config["agent"]
    provider_config = config.get("provider") or {}
    prediction_path = agent_config.get("predictions")
    if prediction_path:
        return {
            "kind": "prediction_file",
            "provider": None,
            "model": None,
            "sha256": sha256_file(Path(prediction_path)),
        }

    from minibench.factory.providers import resolve_provider

    provider_name = str(provider_config.get("name", "generic"))
    resolved_model, resolved_base_url, _ = resolve_provider(
        provider_name,
        model=provider_config.get("model"),
        base_url=provider_config.get("base_url"),
        api_key_env=provider_config.get("api_key_env"),
    )
    return {
        "kind": "model",
        "provider": provider_name,
        "model": resolved_model,
        "base_url": resolved_base_url,
    }


def build_code_fingerprint(extra_paths: Sequence[Path] = ()) -> str:
    """Hash core orchestration, agent, and task-specific source files."""
    package_root = Path(__file__).resolve().parents[1]
    candidate_paths: list[Path] = []
    for subdir in ("core", "experiments", "factory", "tasks", "agents"):
        folder = package_root / subdir
        if folder.is_dir():
            candidate_paths.extend(sorted(folder.glob("*.py")))
    candidate_paths.extend(extra_paths)

    unique_paths = sorted({path.resolve() for path in candidate_paths if path.is_file()})
    file_hashes: dict[str, str] = {}
    for path in unique_paths:
        try:
            key = path.relative_to(package_root).as_posix()
        except ValueError:
            key = path.as_posix()
        file_hashes[key] = sha256_file(path)
    return fingerprint_payload(file_hashes)


def build_run_manifest(
    *,
    task_adapter: BenchmarkTask,
    config: Mapping[str, Any],
    data_path: Path,
    tasks: Sequence[Any],
    work_plan: Sequence[WorkKey],
    evaluation_config: Mapping[str, Any],
    repository_root: Path | None = None,
) -> dict[str, Any]:
    """Assemble the canonical manifest and semantic resume fingerprint."""
    repo_root = repository_root or Path(__file__).resolve().parents[3]
    resolved_data_path = data_path.resolve()
    data_sha256 = sha256_file(resolved_data_path)
    model_identity = resolve_model_identity(config)
    code_sha256 = build_code_fingerprint(task_adapter.code_fingerprint_paths())

    manifest_extras, fingerprint_extras = task_adapter.build_manifest_extras(
        tasks=tasks,
        work_plan=work_plan,
        evaluation_config=evaluation_config,
    )

    semantic_config = {
        section: plain_value(config.get(section, {}))
        for section in ("task", "agent", "provider", "evaluation")
    }
    fingerprint_inputs: dict[str, Any] = {
        "family": task_adapter.family,
        "data_sha256": data_sha256,
        "work_plan": [
            {"task_id": task_id, "mode": mode} for task_id, mode in work_plan
        ],
        "config": semantic_config,
        "model_identity": model_identity,
        "code_sha256": code_sha256,
        **plain_value(fingerprint_extras),
    }
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "family": task_adapter.family,
        "game": task_adapter.game,
        "capabilities": task_adapter.capabilities.to_dict(),
        "created_at": utc_timestamp(),
        "resolved_config": plain_value(config),
        "task_data": {
            "path": str(resolved_data_path),
            "sha256": data_sha256,
        },
        "model_identity": model_identity,
        "git": git_metadata(repo_root),
        "work_plan": [
            {"task_id": task_id, "mode": mode} for task_id, mode in work_plan
        ],
        "fingerprint_inputs": fingerprint_inputs,
        "fingerprint": fingerprint_payload(fingerprint_inputs),
    }
    for key, value in manifest_extras.items():
        if key not in manifest:
            manifest[key] = plain_value(value)
    return manifest


class CheckpointRun:
    """Unified crash-safe checkpoint directory manager for any BenchmarkTask."""

    def __init__(
        self,
        *,
        task_adapter: BenchmarkTask,
        output_dir: str | Path,
        run_name: str,
        on_existing: str,
        manifest: Mapping[str, Any],
        config: Mapping[str, Any],
        data_path: Path,
        tasks: Sequence[Any],
        evaluation_config: Mapping[str, Any],
        work_plan: Sequence[WorkKey],
    ) -> None:
        self.task_adapter = task_adapter
        self.output_dir = Path(output_dir)
        self.run_name = run_name
        self.run_dir = self.output_dir / run_name
        self.on_existing = on_existing
        self.expected_manifest = dict(manifest)
        self.config = plain_value(config)
        self.data_path = data_path
        self.tasks = list(tasks)
        self.tasks_by_id = {
            (t["id"] if isinstance(t, Mapping) else getattr(t, "id")): t
            for t in self.tasks
        }
        self.evaluation_config = dict(evaluation_config)
        self.work_plan = tuple(work_plan)
        if len(set(self.work_plan)) != len(self.work_plan):
            raise ValueError(
                f"{task_adapter.family}: work plan contains duplicate keys"
            )
        self.plan_index = {key: idx for idx, key in enumerate(self.work_plan)}
        self.allowed_artifacts = CORE_ARTIFACTS | task_adapter.extra_allowed_artifacts

        self.results: list[Any] = []
        self.completed_keys: set[WorkKey] = set()
        self.current_key: WorkKey | None = None
        self.created_at = str(manifest["created_at"])
        self.resume_count = 0
        self._lock: RunLock | None = None

    @property
    def planned_total(self) -> int:
        return len(self.work_plan)

    def __enter__(self) -> "CheckpointRun":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = RunLock(
            self.output_dir,
            lock_name=sidecar_lock_name(self.task_adapter.family, self.run_name),
        )
        self._lock.__enter__()
        try:
            self._open_or_resume()
        except BaseException:
            self._lock.__exit__(None, None, None)
            self._lock = None
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        lock = self._lock
        self._lock = None
        if lock is not None:
            lock.__exit__(exc_type, exc, traceback)

    def _open_or_resume(self) -> None:
        if self.run_dir.exists():
            if self.run_dir.is_symlink() or not self.run_dir.is_dir():
                raise ValueError(
                    f"{self.task_adapter.family}: run path must be a real directory: "
                    f"{self.run_dir}"
                )
            if self.on_existing == "error":
                raise FileExistsError(
                    f"run directory already exists: {self.run_dir}; choose a new "
                    "run_name or set run.on_existing=resume"
                )
            if not self.task_adapter.resumable:
                raise ValueError(
                    f"task family {self.task_adapter.family!r} does not support resume"
                )
            existing_names = {p.name for p in self.run_dir.iterdir()}
            if "manifest.json" not in existing_names:
                if existing_names:
                    rendered = ", ".join(sorted(existing_names))
                    raise ValueError(
                        f"cannot resume uninitialized {self.task_adapter.family} run "
                        f"with unexpected file(s): {rendered}"
                    )
                self._initialize_fresh_dir()
                return
            self._resume()
            return

        self.run_dir.mkdir()
        self._initialize_fresh_dir()

    def _initialize_fresh_dir(self) -> None:
        atomic_write_json(self.run_dir / "manifest.json", self.expected_manifest)
        atomic_write_text(
            self.run_dir / "resolved_config.yaml",
            yaml.safe_dump(self.config, sort_keys=False, allow_unicode=True),
        )
        self.task_adapter.prepare_run_dir(
            self.run_dir,
            tasks=self.tasks,
            config=self.config,
            data_path=self.data_path,
        )
        self.results = []
        self.completed_keys = set()
        self._write_snapshot(run_status="running")
        self._write_state(status="running")

    def _resume(self) -> None:
        entries = list(self.run_dir.iterdir())
        unexpected = {p.name for p in entries} - self.allowed_artifacts
        if unexpected:
            rendered = ", ".join(sorted(unexpected))
            raise ValueError(
                f"cannot resume {self.task_adapter.family} run with unexpected "
                f"file(s): {rendered}"
            )
        invalid = {p.name for p in entries if p.is_symlink() or not p.is_file()}
        if invalid:
            rendered = ", ".join(sorted(invalid))
            raise ValueError(
                f"cannot resume {self.task_adapter.family} run with non-file "
                f"artifact(s): {rendered}"
            )
        actual_manifest = self._validate_manifest()
        predictions_path = self.run_dir / "predictions.jsonl"
        state_path = self.run_dir / "run_state.json"
        existing_names = {p.name for p in entries}
        if not predictions_path.is_file():
            later_artifacts = existing_names & {"results.json", "summary.txt", "run_state.json"}
            if later_artifacts:
                rendered = ", ".join(sorted(later_artifacts))
                raise ValueError(
                    f"corrupt {self.task_adapter.family} run: predictions.jsonl is "
                    f"missing while later artifact(s) exist: {rendered}"
                )
        if state_path.is_file():
            state = self._read_state()
            if state["status"] == "completed":
                raise ValueError(
                    f"{self.task_adapter.family} run is already completed: {self.run_dir}; "
                    "choose a new run_name"
                )
            if state["created_at"] != actual_manifest["created_at"]:
                raise ValueError(
                    f"{self.task_adapter.family} state created_at does not match "
                    f"manifest: {self.run_dir}"
                )
            self.created_at = str(actual_manifest["created_at"])
            self.resume_count = int(state["resume_count"]) + 1
        else:
            self.created_at = str(actual_manifest["created_at"])
            self.resume_count = 1
        self.results = self._load_predictions() if predictions_path.is_file() else []
        self.completed_keys = {
            self.task_adapter.result_key(result) for result in self.results
        }
        self.current_key = None
        self._write_snapshot(run_status="running")
        self._write_state(status="running")

    def _validate_manifest(self) -> dict[str, Any]:
        path = self.run_dir / "manifest.json"
        if not path.is_file():
            raise ValueError(
                f"cannot resume {self.task_adapter.family} run without "
                f"manifest.json: {self.run_dir}"
            )
        actual = read_json_object(path)
        if actual.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported {self.task_adapter.family} manifest schema in {path}"
            )
        if actual.get("family") != self.task_adapter.family:
            raise ValueError(
                f"run manifest family mismatch in {path}: "
                f"expected {self.task_adapter.family!r}, got {actual.get('family')!r}"
            )
        if not isinstance(actual.get("created_at"), str) or not actual["created_at"]:
            raise ValueError(f"invalid manifest created_at in {path}")
        inputs = actual.get("fingerprint_inputs")
        if (
            not isinstance(inputs, dict)
            or fingerprint_payload(inputs) != actual.get("fingerprint")
        ):
            raise ValueError(f"corrupt manifest fingerprint in {path}")
        if actual.get("fingerprint") != self.expected_manifest.get("fingerprint"):
            raise ValueError(
                f"{self.task_adapter.family} resume fingerprint mismatch for "
                f"{self.run_dir}; use a new run_name"
            )
        for field in ("task_data", "model_identity", "work_plan"):
            if actual.get(field) != self.expected_manifest.get(field):
                raise ValueError(f"corrupt manifest {field} in {path}")
        return actual

    def _read_state(self) -> dict[str, Any]:
        path = self.run_dir / "run_state.json"
        if not path.is_file():
            raise ValueError(
                f"cannot resume {self.task_adapter.family} run without "
                f"run_state.json: {self.run_dir}"
            )
        state = read_json_object(path)
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported {self.task_adapter.family} state schema in {path}"
            )
        if state.get("status") not in {
            "preparing",
            "running",
            "interrupted",
            "error",
            "completed",
        }:
            raise ValueError(f"invalid run status in {path}")
        if not isinstance(state.get("created_at"), str) or not state["created_at"]:
            raise ValueError(f"invalid state created_at in {path}")
        resume_count = state.get("resume_count")
        if (
            isinstance(resume_count, bool)
            or not isinstance(resume_count, int)
            or resume_count < 0
        ):
            raise ValueError(f"invalid resume_count in {path}")
        return state

    def _load_predictions(self) -> list[Any]:
        path = self.run_dir / "predictions.jsonl"
        if not path.is_file():
            raise ValueError(
                f"cannot resume {self.task_adapter.family} run without "
                f"predictions.jsonl: {self.run_dir}"
            )
        loaded: list[Any] = []
        seen: set[WorkKey] = set()
        for raw in read_jsonl_objects(path):
            try:
                result = self.task_adapter.deserialize_result(
                    raw,
                    tasks_by_id=self.tasks_by_id,
                    evaluation_config=self.evaluation_config,
                )
                key = self.task_adapter.result_key(result)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid {self.task_adapter.family} prediction in {path}: {exc}"
                ) from exc
            if key not in self.plan_index:
                raise ValueError(
                    f"predictions.jsonl contains unknown {self.task_adapter.family} "
                    f"work item: {key[0]}/{key[1]}"
                )
            if key in seen:
                raise ValueError(
                    f"predictions.jsonl contains duplicate {self.task_adapter.family} "
                    f"work item: {key[0]}/{key[1]}"
                )
            seen.add(key)
            loaded.append(result)
        loaded.sort(key=lambda item: self.plan_index[self.task_adapter.result_key(item)])
        return loaded

    def start_work_item(self, key: WorkKey) -> None:
        if key not in self.plan_index:
            raise ValueError(
                f"{self.task_adapter.family}: started unknown work item: "
                f"{key[0]}/{key[1]}"
            )
        if key in self.completed_keys:
            raise ValueError(
                f"{self.task_adapter.family}: restarted completed work item: "
                f"{key[0]}/{key[1]}"
            )
        self.current_key = key
        self._write_state(status="running")

    def record_result(self, result: Any) -> None:
        key = self.task_adapter.result_key(result)
        if key not in self.plan_index:
            raise ValueError(
                f"{self.task_adapter.family}: returned unknown work item: "
                f"{key[0]}/{key[1]}"
            )
        if key in self.completed_keys:
            raise ValueError(
                f"{self.task_adapter.family}: returned duplicate work item: "
                f"{key[0]}/{key[1]}"
            )
        candidate = [*self.results, result]
        candidate.sort(
            key=lambda item: self.plan_index[self.task_adapter.result_key(item)]
        )
        self._write_snapshot(candidate, run_status="running")
        self.results[:] = candidate
        self.completed_keys.add(key)
        self.current_key = None
        self._write_state(status="running")

    def mark_interrupted(self, exc: BaseException) -> None:
        # Reload authoritative predictions in case crash occurred between
        # file replacement and in-memory update.
        try:
            self.results = self._load_predictions()
            self.completed_keys = {
                self.task_adapter.result_key(result) for result in self.results
            }
            if self.current_key in self.completed_keys:
                self.current_key = None
        except (OSError, ValueError):
            pass
        status = (
            "interrupted"
            if isinstance(exc, (KeyboardInterrupt, SystemExit))
            else "interrupted"
        )
        error_text = f"{type(exc).__name__}: {exc}"
        self._write_snapshot(run_status=status, error=error_text)
        self._write_state(
            status=status,
            error={"type": type(exc).__name__, "message": str(exc)},
        )

    def mark_completed(self) -> dict[str, Any]:
        missing = set(self.work_plan) - self.completed_keys
        if missing:
            rendered = ", ".join(
                f"{task_id}/{mode}" for task_id, mode in sorted(missing)
            )
            raise RuntimeError(
                f"cannot complete {self.task_adapter.family} run with missing "
                f"work item(s): {rendered}"
            )
        self.current_key = None
        summary = self._write_snapshot(run_status="completed")
        self._write_state(status="completed")
        return summary

    def _write_snapshot(
        self,
        results: Sequence[Any] | None = None,
        *,
        run_status: str = "running",
        error: str | None = None,
    ) -> dict[str, Any]:
        selected = list(self.results if results is None else results)
        atomic_write_jsonl(
            self.run_dir / "predictions.jsonl",
            (self.task_adapter.serialize_result(item) for item in selected),
        )
        summary = self.task_adapter.summarize(
            selected,
            planned_total=self.planned_total,
            run_status=run_status,
            error=error,
        )
        atomic_write_json(self.run_dir / "results.json", summary)
        summary_text = self.task_adapter.format_summary_text(summary, error=error)
        atomic_write_text(self.run_dir / "summary.txt", summary_text)
        return summary

    def _write_state(
        self,
        *,
        status: str,
        error: Mapping[str, str] | None = None,
    ) -> None:
        atomic_write_json(
            self.run_dir / "run_state.json",
            {
                "schema_version": STATE_SCHEMA_VERSION,
                "family": self.task_adapter.family,
                "status": status,
                "planned_total": self.planned_total,
                "completed_total": len(self.results),
                "remaining_total": self.planned_total - len(self.results),
                "created_at": self.created_at,
                "resume_count": self.resume_count,
                "current_work_key": (
                    {
                        "task_id": self.current_key[0],
                        "mode": self.current_key[1],
                    }
                    if self.current_key is not None
                    else None
                ),
                "error": dict(error) if error is not None else None,
                "updated_at": utc_timestamp(),
            },
        )
