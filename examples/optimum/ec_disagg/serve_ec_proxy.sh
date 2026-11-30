#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rebellions Inc. All rights reserved.
#
# Usage: PRODUCER_URLS=http://127.0.0.1:8100 bash serve_ec_proxy.sh
# List multiple producer URLs separated by commas.

set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PRODUCER_URLS="${PRODUCER_URLS:-http://127.0.0.1:8100}"
CONSUMER_URLS="${CONSUMER_URLS:-http://127.0.0.1:9200}"
PROXY_PORT="${PROXY_PORT:-1900}"

exec python "$script_dir/ec_proxy.py" \
    --host 0.0.0.0 \
    --port "$PROXY_PORT" \
    --encode-servers-urls "$PRODUCER_URLS" \
    --decode-servers-urls "$CONSUMER_URLS" \
    "$@"
