"""Exercise WSL launcher dispatch without importing clients or making requests."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = (
    "run_zebra_history_wsl.sh",
    "run_zebra_paired_wsl.sh",
    "resume_zebra_history_parallel_wsl.sh",
)


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires POSIX bash (WSL or CI)")
class ZebraLauncherCompatibilityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mini bench launch ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "scripts").mkdir()
        for name in (*LAUNCHERS, "zebra_python_env.sh"):
            shutil.copyfile(ROOT / "scripts" / name, self.root / "scripts" / name)
        self.env = os.environ.copy()
        self.env.pop("MINIBENCH_PYTHON", None)
        self.env.pop("VIRTUAL_ENV", None)
        self.env["HOME"] = str(self.root / "home")

    def interpreter(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '#!/usr/bin/env bash\nprintf "%s\\n" "$0" "$@"\nexit "${FAKE_EXIT:-0}"\n',
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def launch(self, name, *args):
        return subprocess.run(
            ["bash", str(self.root / "scripts" / name), *map(str, args)],
            input="", text=True, capture_output=True, env=self.env, cwd=self.root,
            timeout=10,
        )

    def test_all_launchers_prefer_activated_environment_to_legacy_venv(self):
        activated = self.interpreter(self.root / "active env/bin/python")
        self.interpreter(self.root / ".venv-wsl/bin/python")
        self.env["VIRTUAL_ENV"] = str(activated.parent.parent)
        for launcher in LAUNCHERS:
            with self.subTest(launcher=launcher):
                result = self.launch(launcher, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[0], str(activated))
                self.assertIn("--help", result.stdout.splitlines())
                self.assertEqual(result.stderr, "")

    def test_explicit_interpreter_override_takes_priority(self):
        override = self.interpreter(self.root / "custom python")
        self.env["MINIBENCH_PYTHON"] = str(override)
        self.env["VIRTUAL_ENV"] = str(self.root / "active")
        self.interpreter(self.root / "active/bin/python")
        result = self.launch("run_zebra_paired_wsl.sh", "--preflight")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], str(override))
        self.assertEqual(result.stdout.splitlines()[-2:], ["--ask-key", "--preflight"])

    def test_invalid_explicit_interpreter_does_not_fall_back(self):
        self.interpreter(self.root / ".venv-wsl/bin/python")
        self.env["MINIBENCH_PYTHON"] = str(self.root / "missing-python")
        result = self.launch("run_zebra_history_wsl.sh", "--preflight")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MINIBENCH_PYTHON is not executable", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_documented_environment_then_legacy_fallback(self):
        standard = self.interpreter(Path(self.env["HOME"]) / ".venvs/minibench/bin/python")
        legacy = self.interpreter(self.root / ".venv-wsl/bin/python")
        result = self.launch("run_zebra_history_wsl.sh", "--preflight")
        self.assertEqual(result.stdout.splitlines()[0], str(standard))
        standard.unlink()
        result = self.launch("run_zebra_history_wsl.sh", "--preflight")
        self.assertEqual(result.stdout.splitlines()[0], str(legacy))

    def test_resume_missing_argument_reaches_python_and_preserves_exit(self):
        self.env["MINIBENCH_PYTHON"] = str(self.interpreter(self.root / "python"))
        self.env["FAKE_EXIT"] = "2"
        result = self.launch("resume_zebra_history_parallel_wsl.sh")
        self.assertEqual(result.returncode, 2)
        self.assertIn("resume_zebra_history_parallel.py", result.stdout)
        self.assertEqual(result.stderr, "")
        self.assertEqual(list(self.root.rglob("parallel-console.log")), [])

    def test_resume_options_before_batch_path_log_to_correct_directory(self):
        self.env["MINIBENCH_PYTHON"] = str(self.interpreter(self.root / "python"))
        self.env["FAKE_EXIT"] = "7"
        batch = self.root / "batch with spaces"
        batch.mkdir()
        result = self.launch("resume_zebra_history_parallel_wsl.sh", "--workers", "4", batch, "--inspect")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout, (batch / "parallel-console.log").read_text())
        self.assertEqual(result.stdout.splitlines()[-4:], ["--workers", "4", str(batch), "--inspect"])


if __name__ == "__main__":
    unittest.main()
