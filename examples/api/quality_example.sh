#!/bin/bash
# Example: API 质量评估任务

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Source environment variables from .env file if it exists
if [ -f "$PROJECT_ROOT/.env" ]; then
    source "$PROJECT_ROOT/.env"
fi

# Set default values if not provided in environment
API_MODEL_NAME="${CHAT_MODEL_NAME}"
API_URL="${OPENAI_BASE_URL}"
API_KEY="${OPENAI_API_KEY}"

python -m datatagger.tagger.unified_tagger_api \
  --tag_mission QUALITY \
  --input_file "$PROJECT_ROOT/data/alpaca_zh_demo.json" \
  --output_file "$PROJECT_ROOT/data/tagged/alpaca_zh_demo_quality.jsonl" \
  --api_url $API_URL \
  --api_key $API_KEY \
  --batch_size 8 \
  --api_model_name $API_MODEL_NAME
