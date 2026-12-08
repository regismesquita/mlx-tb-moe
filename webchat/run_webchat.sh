#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
exec "${PYTHON_BIN:-python3}" server.py \
    --host "${WEBCHAT_HOST:-0.0.0.0}" \
    --port "${WEBCHAT_PORT:-8088}" \
    --omlx-url "${OMLX_BASE_URL:-http://127.0.0.1:18100}" \
    --main-model "${WEBCHAT_MAIN_MODEL-DeepSeek-V4.1-Flash-1017-oQ4e-mtp}" \
    --summarizer-model "${WEBCHAT_SUMMARIZER_MODEL-Qwen4-35B-A3B-oQ4e-mtp}" \
    "$@"
