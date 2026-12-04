#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Rebellions Inc. All rights reserved.
#
# Start EC disaggregation llm using RblnECCPUConnector.
#
# Usage:
#   bash serve_ec_llm.sh
#
# The proxy forwards encoder transfer parameters for NIXL reads.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [ -f "$REPO_ROOT/.venv/bin/activate" ]; then
    source "$REPO_ROOT/.venv/bin/activate"
fi

MODEL_ID="${1:-Qwen3-VL-8B-Instruct}"
PORT="${2:-9100}"

EC_CPU_BYTES="${EC_CPU_BYTES:-1073741824}"

# LLM devices
LLM_DEVICES="${LLM_DEVICES:-22,23,24,25,26,27,28,29}"

export RBLN_VISIBLE_DEVICES=$LLM_DEVICES
exec vllm serve "$MODEL_ID" \
    --port "$PORT" \
    --model-impl optimum \
    --mm-processor-kwargs '{"max_pixels": 802816}' \
    --ec-transfer-config "{
        \"ec_connector\": \"RblnECCPUConnector\",
        \"ec_role\": \"ec_consumer\",
        \"ec_connector_extra_config\": {
            \"ec_cpu_bytes\": $EC_CPU_BYTES
        }
    }"
