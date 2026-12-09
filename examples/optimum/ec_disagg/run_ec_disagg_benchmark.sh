#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Rebellions Inc. All rights reserved.
#
# EC disaggregation benchmark on the optimum model path.
#
# Launches the producers, the consumer and upstream vLLM's EPD proxy, waits for
# them to be ready, and runs the benchmark through the proxy.
#
# Usage:
#   bash examples/optimum/ec_disagg/run_ec_disagg_benchmark.sh
#
# Override any variable via env:
#   NUM_PRODUCERS=4 NUM_PROMPTS=10 bash examples/optimum/ec_disagg/run_ec_disagg_benchmark.sh
#
set -euo pipefail

###############################################################################
# Activate venv
###############################################################################
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [ -f "$REPO_ROOT/.venv/bin/activate" ]; then
    source "$REPO_ROOT/.venv/bin/activate"
fi

###############################################################################
# Configuration
###############################################################################
MODEL="${MODEL:-Qwen3-VL-8B-Instruct}"
NUM_PRODUCERS="${NUM_PRODUCERS:-2}"
NUM_PROMPTS="${NUM_PROMPTS:-4}"
REQUEST_RATE="${REQUEST_RATE:-0.5}"
BENCH_NUM_WARMUPS="${BENCH_NUM_WARMUPS:-0}"

# Ports
PRODUCER_BASE_PORT="${PRODUCER_BASE_PORT:-8100}"
CONSUMER_PORT="${CONSUMER_PORT:-8200}"
PROXY_PORT="${PROXY_PORT:-8000}"

# Devices: one per producer from PRODUCER_BASE_DEVICE on.
PRODUCER_BASE_DEVICE="${PRODUCER_BASE_DEVICE:-8}"
CONSUMER_DEVICES="${CONSUMER_DEVICES:-0,1,2,3,4,5,6,7}"

# Logging
LOG_PATH="${LOG_PATH:-./logs/ec_disagg}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-600}"

# Benchmark
BENCH_DATASET="${BENCH_DATASET:-lmarena-ai/VisionArena-Chat}"
BENCH_BACKEND="${BENCH_BACKEND:-openai-chat}"

###############################################################################
# Derived
###############################################################################
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START_TIME="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_PATH"

declare -a PIDS=()

###############################################################################
# Helpers
###############################################################################
wait_for_server() {
    local port=$1
    local name=${2:-"server on :$port"}
    echo "[wait] Waiting for $name ..."
    timeout "$TIMEOUT_SECONDS" bash -c "
        until curl -sf http://127.0.0.1:$port/health > /dev/null 2>&1; do
            sleep 2
        done" && echo "[wait] $name is ready." && return 0
    echo "[wait] TIMEOUT waiting for $name" >&2
    return 1
}

cleanup() {
    echo ""
    echo "[cleanup] Stopping all processes..."
    trap - INT TERM

    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    sleep 2
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -9 "$pid" 2>/dev/null || true
        fi
    done

    echo "[cleanup] Done."
    exit 0
}

trap cleanup INT TERM

###############################################################################
# Print config
###############################################################################
cat <<EOF
============================================================
  EC Disaggregated Benchmark (RblnECCPUConnector)
============================================================
  Model:        $MODEL
  Producers:    $NUM_PRODUCERS on devices $PRODUCER_BASE_DEVICE..$((PRODUCER_BASE_DEVICE + NUM_PRODUCERS - 1))
  Consumer:     port $CONSUMER_PORT, devices $CONSUMER_DEVICES
  Proxy:        port $PROXY_PORT
  Prompts:      $NUM_PROMPTS @ ${REQUEST_RATE} req/s
  Logs:         $LOG_PATH/
============================================================
EOF

###############################################################################
# 1. Start the consumer
###############################################################################
echo ""
echo "[1/4] Starting the consumer..."

CONSUMER_LOG="$LOG_PATH/consumer_${START_TIME}.log"
RBLN_VISIBLE_DEVICES=$CONSUMER_DEVICES \
    bash "$SCRIPT_DIR/serve_ec_consumer.sh" "$MODEL" "$CONSUMER_PORT" \
    > "$CONSUMER_LOG" 2>&1 &
PIDS+=($!)

###############################################################################
# 2. Start the producers
###############################################################################
echo ""
echo "[2/4] Starting $NUM_PRODUCERS producer(s)..."

PRODUCER_URLS=""
for i in $(seq 0 $((NUM_PRODUCERS - 1))); do
    PRODUCER_LOG="$LOG_PATH/producer${i}_${START_TIME}.log"
    RBLN_VISIBLE_DEVICES=$((PRODUCER_BASE_DEVICE + i)) \
        bash "$SCRIPT_DIR/serve_ec_producer.sh" \
            "$MODEL" $((PRODUCER_BASE_PORT + i)) \
        > "$PRODUCER_LOG" 2>&1 &
    PIDS+=($!)
    [ -n "$PRODUCER_URLS" ] && PRODUCER_URLS+=","
    PRODUCER_URLS+="http://127.0.0.1:$((PRODUCER_BASE_PORT + i))"
done

wait_for_server "$CONSUMER_PORT" "consumer"
for i in $(seq 0 $((NUM_PRODUCERS - 1))); do
    wait_for_server $((PRODUCER_BASE_PORT + i)) "producer $i"
done

###############################################################################
# 3. Start the proxy
###############################################################################
echo ""
echo "[3/4] Starting the proxy..."

PROXY_LOG="$LOG_PATH/proxy_${START_TIME}.log"
PRODUCER_URLS=$PRODUCER_URLS \
CONSUMER_URLS="http://127.0.0.1:$CONSUMER_PORT" \
PROXY_PORT=$PROXY_PORT \
    bash "$SCRIPT_DIR/serve_ec_proxy.sh" \
    > "$PROXY_LOG" 2>&1 &
PIDS+=($!)

wait_for_server "$PROXY_PORT" "proxy"

echo ""
echo "============================================================"
echo "  All services are up!"
echo "============================================================"

###############################################################################
# 4. Run benchmark
###############################################################################
if [ "${BENCH_SKIP:-0}" != "1" ]; then
    echo ""
    echo "[4/4] Running benchmark ($NUM_PROMPTS prompts, rate=$REQUEST_RATE)..."

    BENCH_LOG="$LOG_PATH/bench_${START_TIME}.log"

    vllm bench serve \
        --model "$MODEL" \
        --backend "$BENCH_BACKEND" \
        --endpoint /v1/chat/completions \
        --dataset-name hf \
        --dataset-path "$BENCH_DATASET" \
        --seed 0 \
        --num-prompts "$NUM_PROMPTS" \
        --request-rate "$REQUEST_RATE" \
        --num-warmups "$BENCH_NUM_WARMUPS" \
        --port "$PROXY_PORT" \
        2>&1 | tee "$BENCH_LOG"

    echo ""
    echo "============================================================"
    echo "  Benchmark complete."
    echo "  Logs: $LOG_PATH/*_${START_TIME}.log"
    echo "============================================================"

    ###############################################################################
    # Cleanup
    ###############################################################################
    cleanup
else
    echo ""
    echo "============================================================"
    echo "  BENCH_SKIP=1 — services running; drive externally."
    echo "  Proxy:     http://127.0.0.1:$PROXY_PORT"
    echo "  Logs:      $LOG_PATH/*_${START_TIME}.log"
    echo "  Ctrl+C or \`kill $$\` to stop."
    echo "============================================================"
    # Block until signal; trap invokes cleanup().
    while true; do sleep 3600; done
fi
