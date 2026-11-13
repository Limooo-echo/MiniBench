#!/usr/bin/env bash
set -uo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root" || exit 1
source "$project_root/scripts/zebra_python_env.sh"
python_cmd="$(zebra_python)" || exit 1
export PYTHONUNBUFFERED=1
# Let argparse report help/errors before opening any log. Options may precede
# the positional batch directory, so it is not necessarily $1.
batch_dir=""
workers_value=false
for arg in "$@"; do
  if $workers_value; then
    workers_value=false
    continue
  fi
  case "$arg" in
    --workers) workers_value=true ;;
    --workers=*|--inspect) ;;
    -*) exec "$python_cmd" "$project_root/scripts/resume_zebra_history_parallel.py" "$@" ;;
    *)
      if [[ -n "$batch_dir" ]]; then
        exec "$python_cmd" "$project_root/scripts/resume_zebra_history_parallel.py" "$@"
      fi
      batch_dir="$arg"
      ;;
  esac
done
if [[ -z "$batch_dir" || ! -d "$batch_dir" ]] || $workers_value; then
  exec "$python_cmd" "$project_root/scripts/resume_zebra_history_parallel.py" "$@"
fi
"$python_cmd" "$project_root/scripts/resume_zebra_history_parallel.py" "$@" 2>&1 | tee -a "$batch_dir/parallel-console.log"
result=${PIPESTATUS[0]}
if [[ -t 0 ]]; then
  printf '\nParallel runner exited with status %s. Results remain on disk.\n' "$result"
  read -r -p 'Press Enter to close... ' _
fi
exit "$result"
