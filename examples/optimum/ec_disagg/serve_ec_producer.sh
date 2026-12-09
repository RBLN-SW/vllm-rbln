#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Rebellions Inc. All rights reserved.
#
# Start the EC producer: an encoder-only instance on the optimum model path that
# encodes images and serves the outputs to consumers over NIXL.
#
# Usage:
#   RBLN_VISIBLE_DEVICES=8 bash serve_ec_producer.sh [MODEL] [PORT]
#
# MODEL must be the same string on the producer and the consumer: it is part of
# the compatibility hash the two compare. A consumer on another host needs
# VLLM_EC_SIDE_CHANNEL_HOST set to an address of this host it can reach. Each
# producer takes a free side-channel port unless VLLM_EC_SIDE_CHANNEL_PORT sets
# one; producers sharing a host then need distinct values.
set -euo pipefail

MODEL="${1:-Qwen3-VL-8B-Instruct}"
PORT="${2:-8100}"
MAX_PIXELS="${MAX_PIXELS:-802816}"
EC_CPU_BYTES="${EC_CPU_BYTES:-1073741824}"

export RBLN_VISIBLE_DEVICES="${RBLN_VISIBLE_DEVICES:-8}"

exec vllm serve "$MODEL" \
    --port "$PORT" \
    --model-impl optimum \
    --enable-request-id-headers \
    --mm-processor-kwargs "{\"max_pixels\": $MAX_PIXELS}" \
    --ec-transfer-config "{
        \"ec_connector\": \"RblnECCPUConnector\",
        \"ec_role\": \"ec_producer\",
        \"ec_connector_extra_config\": {\"ec_cpu_bytes\": $EC_CPU_BYTES}
    }"
