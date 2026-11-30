#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Rebellions Inc. All rights reserved.
#
# Benchmark a running vLLM server or EC proxy.
# Usage: MODEL=/path/to/model PORT=1900 bash run_ec_disagg_benchmark.sh [BENCH_ARGS...]

set -euo pipefail
: "${MODEL:?Set MODEL to the compiled model path or served model name}"

LOG_PATH="${LOG_PATH:-./logs/ec_disagg}"
mkdir -p "$LOG_PATH"

vllm bench serve \
    --model "$MODEL" \
    --backend "${BENCH_BACKEND:-openai-chat}" \
    --endpoint /v1/chat/completions \
    --dataset-name hf \
    --dataset-path "${BENCH_DATASET:-lmarena-ai/VisionArena-Chat}" \
    --seed 0 \
    --num-prompts "${NUM_PROMPTS:-4}" \
    --request-rate "${REQUEST_RATE:-0.5}" \
    --num-warmups "${BENCH_NUM_WARMUPS:-0}" \
    --port "${PORT:-1900}" \
    "$@" 2>&1 | tee "$LOG_PATH/bench_$(date +%Y%m%d_%H%M%S).log"
