#!/usr/bin/env bash
# ==============================================================================
# MiniBench — Run the complete benchmark suite (all 14 tracks across D/R/H/V)
# ==============================================================================
# Examples:
#   # Full suite (text on DeepSeek + multimodal on Qwen) with CoT agent:
#   AGENT=cot bash scripts/run_all.sh
#
#   # Text-only full suite on DeepSeek (skip visual tracks):
#   PROVIDER=deepseek RUN_MULTIMODAL=false AGENT=direct bash scripts/run_all.sh
#
#   # Quick 1-task-per-track smoke test:
#   PROVIDER=deepseek RUN_MULTIMODAL=false AGENT=direct LIMIT=1 bash scripts/run_all.sh
#
#   # Dry-run to inspect all composed configs without calling any API:
#   DRY_RUN=true bash scripts/run_all.sh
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
AGENT="${AGENT:-cot}"
PROVIDER="${PROVIDER:-deepseek}"
MODEL="${MODEL:-}"
VISION_PROVIDER="${VISION_PROVIDER:-qwen}"
VISION_MODEL="${VISION_MODEL:-}"
RUN_MULTIMODAL="${RUN_MULTIMODAL:-true}"
LIMIT="${LIMIT:-}"
SMOKE="${SMOKE:-false}"
OUTPUT_DIR="${OUTPUT_DIR:-runs}"
ON_EXISTING="${ON_EXISTING:-error}"
DRY_RUN="${DRY_RUN:-false}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%d-%H%M%S)}"

# --- Complete benchmark suite (11 text tracks + 3 visual tracks = 14 tracks) --
TEXT_TASKS=(
  # Direct Reasoning (D)
  "zebra_direct"
  "one_stroke_direct"
  "xiangqi_direct"
  "mahjong_direct"
  # Rule Adaptation (R)
  "zebra_rules"
  "xiangqi_rules"
  "mahjong_rules"
  # History & State Tracking (H)
  "zebra_history"
  "one_stroke_history"
  "xiangqi_history"
  "mahjong_history"
)

VISION_TASKS=(
  # Visual / Multimodal Reasoning (V)
  "one_stroke_multimodal"
  "xiangqi_multimodal"
  "mahjong_multimodal"
)

run_one_task() {
  local task_name="$1"
  local provider_name="$2"
  local model_name="$3"

  local run_name="${task_name}__${AGENT}__${provider_name}__${RUN_TAG}"
  local cmd=(
    "$PYTHON_CMD" -m minibench.cli run
    --task "$task_name"
    --agent "$AGENT"
    --provider "$provider_name"
    --output-dir "$OUTPUT_DIR"
    --run-name "$run_name"
    --on-existing "$ON_EXISTING"
  )
  [[ -n "$model_name" ]] && cmd+=(--model "$model_name")
  [[ -n "$LIMIT" ]] && cmd+=(--limit "$LIMIT")
  [[ "$SMOKE" == "true" ]] && cmd+=(--smoke)
  [[ "$DRY_RUN" == "true" ]] && cmd+=(--dry-run)

  printf '\n[MiniBench] Running task=%s | agent=%s | provider=%s | run=%s\n' \
    "$task_name" "$AGENT" "$provider_name" "$run_name"
  "${cmd[@]}"
}

for task in "${TEXT_TASKS[@]}"; do
  run_one_task "$task" "$PROVIDER" "$MODEL"
done

if [[ "$RUN_MULTIMODAL" == "true" ]]; then
  for task in "${VISION_TASKS[@]}"; do
    run_one_task "$task" "$VISION_PROVIDER" "$VISION_MODEL"
  done
else
  printf '\n[MiniBench] Skipping visual tracks (RUN_MULTIMODAL=%s).\n' "$RUN_MULTIMODAL"
fi

printf '\n[MiniBench] Suite finished. Artifacts saved under: %s (tag: %s)\n' \
  "$OUTPUT_DIR" "$RUN_TAG"
