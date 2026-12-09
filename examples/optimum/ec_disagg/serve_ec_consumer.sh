#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Rebellions Inc. All rights reserved.
#
# Start the EC consumer: the prefill+decode instance on the optimum model path.
# It loads no vision encoder and reads each image's encoder output from a
# producer over NIXL.
#
# Usage:
#   RBLN_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash serve_ec_consumer.sh [MODEL] [PORT]
#
# MODEL must be the same string as on the producer. RBLN_VISIBLE_DEVICES lists
# as many devices as the language model was compiled for.
set -euo pipefail

MODEL="${1:-Qwen3-VL-8B-Instruct}"
PORT="${2:-8200}"
MAX_PIXELS="${MAX_PIXELS:-802816}"
EC_CPU_BYTES="${EC_CPU_BYTES:-1073741824}"

export RBLN_VISIBLE_DEVICES="${RBLN_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

exec vllm serve "$MODEL" \
    --port "$PORT" \
    --model-impl optimum \
    --enable-request-id-headers \
    --mm-processor-kwargs "{\"max_pixels\": $MAX_PIXELS}" \
    --ec-transfer-config "{
        \"ec_connector\": \"RblnECCPUConnector\",
        \"ec_role\": \"ec_consumer\",
        \"ec_connector_extra_config\": {\"ec_cpu_bytes\": $EC_CPU_BYTES}
    }"
