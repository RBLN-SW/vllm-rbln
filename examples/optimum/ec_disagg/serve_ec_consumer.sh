#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rebellions Inc. All rights reserved.
#
# Start the consumer before the producers so the NIXL metadata port is ready.
# Usage: RBLN_VISIBLE_DEVICES=24,25,26,27 bash serve_ec_consumer.sh MODEL [PORT] [SERVE_ARGS...]

set -euo pipefail
MODEL="${1:?Usage: serve_ec_consumer.sh MODEL [PORT] [SERVE_ARGS...]}"
shift
PORT=9200
if [[ $# -gt 0 && $1 != -* ]]; then
    PORT="$1"
    shift
fi
PULL_HOST="${PULL_HOST:-0.0.0.0}"
PULL_PORT="${PULL_PORT:-16100}"
MM_PROCESSOR_KWARGS=${MM_PROCESSOR_KWARGS:-'{"max_pixels": 802816}'}

: "${RBLN_VISIBLE_DEVICES:?Set RBLN_VISIBLE_DEVICES for the consumer}"
exec vllm serve "$MODEL" \
    --port "$PORT" \
    --model-impl optimum \
    --mm-processor-kwargs "$MM_PROCESSOR_KWARGS" \
    --ec-transfer-config "{
        \"ec_connector\": \"RblnECNixlConnector\",
        \"ec_role\": \"ec_consumer\",
        \"ec_connector_extra_config\": {
            \"pull_host\": \"$PULL_HOST\",
            \"pull_port\": $PULL_PORT
        }
    }" \
    "$@"
