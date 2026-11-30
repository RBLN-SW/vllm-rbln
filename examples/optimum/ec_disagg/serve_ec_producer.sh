#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rebellions Inc. All rights reserved.
#
# Usage: RBLN_VISIBLE_DEVICES=20 bash serve_ec_producer.sh MODEL [PORT] [SERVE_ARGS...]
# Use the same model as the consumer. Start each producer on its own port.

set -euo pipefail
MODEL="${1:?Usage: serve_ec_producer.sh MODEL [PORT] [SERVE_ARGS...]}"
shift
PORT=8100
if [[ $# -gt 0 && $1 != -* ]]; then
    PORT="$1"
    shift
fi
LLM_HOST="${LLM_HOST:-127.0.0.1}"
LLM_PULL_PORT="${LLM_PULL_PORT:-16100}"

: "${RBLN_VISIBLE_DEVICES:?Set RBLN_VISIBLE_DEVICES for the producer}"
exec vllm serve "$MODEL" \
    --port "$PORT" \
    --model-impl optimum \
    --ec-transfer-config "{
        \"ec_connector\": \"RblnECNixlConnector\",
        \"ec_role\": \"ec_producer\",
        \"ec_connector_extra_config\": {
            \"llm_host\": \"$LLM_HOST\",
            \"llm_pull_port\": $LLM_PULL_PORT
        }
    }" \
    "$@"
