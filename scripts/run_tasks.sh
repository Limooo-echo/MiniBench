#!/usr/bin/env bash
# ==============================================================================
# MiniBench — Run selected benchmark task categories
# ==============================================================================
# Edit the TASKS array below to choose which benchmark tracks to run, OR pass
# task names directly as command-line arguments.
#
# Examples:
#   # Run the TASKS configured in this file:
#   bash scripts/run_tasks.sh
#
#   # Override tasks and settings from the command line:
#   AGENT=direct PROVIDER=deepseek LIMIT=1 bash scripts/run_tasks.sh \
#     zebra_direct one_stroke_direct xiangqi_rules mahjong_direct
#
#   # Inspect resolved configs without calling any API:
#   DRY_RUN=true bash scripts/run_tasks.sh
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

if [[ -n "${MINIBENCH_PYTHON:-}" ]]; then
  PYTHON_CMD="$MINIBENCH_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_CMD="python3"
else
  PYTHON_CMD="python"
fi

# --- Configurable evaluation settings (override via environment variables) ----
AGENT="${AGENT:-direct}"
PROVIDER="${PROVIDER:-deepseek}"
MODEL="${MODEL:-}"
VISION_PROVIDER="${VISION_PROVIDER:-qwen}"
VISION_MODEL="${VISION_MODEL:-}"
LIMIT="${LIMIT:-}"
SMOKE="${SMOKE:-false}"
OUTPUT_DIR="${OUTPUT_DIR:-runs}"
ON_EXISTING="${ON_EXISTING:-error}"
DRY_RUN="${DRY_RUN:-false}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%d-%H%M%S)}"

# --- Selected task categories (uncomment/comment to customize) ----------------
TASKS=(
  # --- Direct Reasoning (D) ---
  "zebra_direct"
  "one_stroke_direct"
  # "xiangqi_direct"
  "mahjong_direct"

  # --- Rule Adaptation (R) ---
  # "zebra_rules"
  "xiangqi_rules"
  # "mahjong_rules"

  # --- History & State Tracking (H) ---
  # "zebra_history"
  # "one_stroke_history"
  # "xiangqi_history"
  # "mahjong_history"

  # --- Visual / Multimodal (V, uses VISION_PROVIDER) ---
  # "one_stroke_multimodal"
  # "xiangqi_multimodal"
  # "mahjong_multimodal"
)

# Command-line arguments override the TASKS list when provided.
if [[ "$#" -gt 0 ]]; then
  TASKS=("$@")
fi

if [[ "${#TASKS[@]}" -eq 0 ]]; then
  echo "[MiniBench] Error: TASKS list is empty. Uncomment at least one task or pass task names as arguments." >&2
  exit 1
fi

for task in "${TASKS[@]}"; do
  if [[ "$task" == *_multimodal ]]; then
    effective_provider="$VISION_PROVIDER"
    effective_model="$VISION_MODEL"
  else
    effective_provider="$PROVIDER"
    effective_model="$MODEL"
  fi

  run_name="${task}__${AGENT}__${effective_provider}__${RUN_TAG}"
  cmd=(
    "$PYTHON_CMD" -m minibench.cli run
    --task "$task"
    --agent "$AGENT"
    --provider "$effective_provider"
    --output-dir "$OUTPUT_DIR"
    --run-name "$run_name"
    --on-existing "$ON_EXISTING"
  )
  [[ -n "$effective_model" ]] && cmd+=(--model "$effective_model")
  [[ -n "$LIMIT" ]] && cmd+=(--limit "$LIMIT")
  [[ "$SMOKE" == "true" ]] && cmd+=(--smoke)
  [[ "$DRY_RUN" == "true" ]] && cmd+=(--dry-run)

  printf '\n[MiniBench] Running task=%s | agent=%s | provider=%s | run=%s\n' \
    "$task" "$AGENT" "$effective_provider" "$run_name"
  "${cmd[@]}"
done

printf '\n[MiniBench] Selected tasks finished (%d run(s)). Artifacts saved under: %s (tag: %s)\n' \
  "${#TASKS[@]}" "$OUTPUT_DIR" "$RUN_TAG"
