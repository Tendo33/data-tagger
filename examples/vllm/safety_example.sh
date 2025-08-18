#!/bin/bash
# Example: VLLM 安全任务

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Source environment variables from .env file if it exists
if [ -f "$PROJECT_ROOT/.env" ]; then
    source "$PROJECT_ROOT/.env"
fi

# Set default model path if not provided in environment
VLLM_MODEL_PATH="${LLM_MODEL_PATH:-/mnt/public/base_llms/hub/AI-ModelScope/Qwen3-8B}"

python -m datatagger.tagger.unified_tagger_vllm \
  --tag_mission SAFETY \
  --input_file "$PROJECT_ROOT/data/alpaca_zh_demo.json" \
  --output_file "$PROJECT_ROOT/data/tagged/alpaca_zh_demo_safety.jsonl" \
  --vllm_model_path "$VLLM_MODEL_PATH" \
  --batch_size 8 \
  --device 0 \
  --tensor_parallel_size 1 \
  --gpu_memory_utilization 0.3 \
  --prompt_field instruction \
  --output_field output \
  --enable_thinking False \
  --checkpoint_every 10 \
  --log_level INFO