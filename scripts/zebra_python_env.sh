#!/usr/bin/env bash
# Shared interpreter selection for Zebra launchers. Source after project_root is set.
zebra_python() {
  if [[ -n "${MINIBENCH_PYTHON:-}" ]]; then
    if ! command -v "$MINIBENCH_PYTHON" >/dev/null 2>&1; then
      printf 'MINIBENCH_PYTHON is not executable: %s\n' "$MINIBENCH_PYTHON" >&2
      return 1
    fi
    printf '%s\n' "$MINIBENCH_PYTHON"
  elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    printf '%s\n' "$VIRTUAL_ENV/bin/python"
  elif [[ -x "$HOME/.venvs/minibench/bin/python" ]]; then
    printf '%s\n' "$HOME/.venvs/minibench/bin/python"
  elif [[ -x "$project_root/.venv-wsl/bin/python" ]]; then
    printf '%s\n' "$project_root/.venv-wsl/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  elif command -v python >/dev/null 2>&1; then
    command -v python
  else
    printf 'Python was not found. Activate the MiniBench environment or set MINIBENCH_PYTHON.\n' >&2
    return 1
  fi
}
