#!/usr/bin/env bash
set -uo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root" || exit 1
source "$project_root/scripts/zebra_python_env.sh"
python_cmd="$(zebra_python)" || exit 1
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
"$python_cmd" "$project_root/scripts/run_zebra_history_batch.py" "$@"
result=$?
if [[ -t 0 && " ${*:-} " != *" --preflight "* ]]; then
  printf '\nLauncher exited with status %s. Results remain on disk.\n' "$result"
  read -r -p 'Press Enter to close this terminal... ' _
fi
exit "$result"
