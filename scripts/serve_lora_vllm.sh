#!/usr/bin/env bash
# Serve Qwen/Qwen3.5-9B (optionally + LoRA adapter) via vLLM.
#
# Set $VLLM_BIN to the vllm executable for your environment, e.g.
#     export VLLM_BIN=/path/to/your/vllm-venv/bin/vllm
# Defaults to whatever `vllm` is on $PATH.
# Once running, eval with:
#     uv run python scripts/eval_openai_compat.py --config configs/qwen3.5-9b-lora.json
# (configs point at http://localhost:8000/v1)
#
# vLLM routes requests with model=<adapter-name> to the LoRA adapter,
# requests with model=<base-model> to the unadapted base.

set -euo pipefail

VLLM_BIN="${VLLM_BIN:-vllm}"
ADAPTER_DIR="${ADAPTER_DIR:-}"           # empty -> base only
ADAPTER_NAME="${ADAPTER_NAME:-qwen3.5-9b-lora}"
PORT="${PORT:-8000}"
GPU="${GPU:-0}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"   # cover up to n=2048 prompts
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"

ARGS=(
    "$BASE_MODEL"
    --port "$PORT"
    --dtype bfloat16
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization 0.9
)

if [[ -n "$ADAPTER_DIR" ]]; then
    if [[ ! -f "$ADAPTER_DIR/adapter_model.safetensors" ]]; then
        echo "Adapter not found at $ADAPTER_DIR/adapter_model.safetensors" >&2
        exit 1
    fi
    ARGS+=(
        --enable-lora
        --lora-modules "$ADAPTER_NAME=$ADAPTER_DIR"
        --max-lora-rank "$MAX_LORA_RANK"
    )
fi

CUDA_VISIBLE_DEVICES="$GPU" exec "$VLLM_BIN" serve "${ARGS[@]}"
