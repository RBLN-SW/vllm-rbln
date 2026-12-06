#!/usr/bin/env bash
# --model-compile enables these tests; -m excludes the unit tests.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

require_env HF_TOKEN

declare -A group_paths=(
  [basic_correctness]=tests/vllm/basic_correctness
  [compile]=tests/vllm/compile
  [dp]=tests/vllm/distributed
  [entrypoints]=tests/vllm/entrypoints
  [specdec]=tests/vllm/v1/spec_decode
  [core]=tests/vllm/v1/core
  [sample]=tests/vllm/v1/sample
)

paths=(tests/vllm)
group=""
if [ "${1:-}" = "--group" ]; then
  if [ "$#" -lt 2 ]; then
    echo "--group requires a group name" >&2
    exit 2
  fi
  group="$2"
  if [ "$group" = "others" ]; then
    for path in "${group_paths[@]}"; do
      paths+=(--ignore "$path")
    done
  elif [ -n "$group" ] && [ -n "${group_paths[$group]:-}" ]; then
    paths=("${group_paths[$group]}")
  else
    echo "unknown e2e group: $group" >&2
    exit 2
  fi
  LANE_NAME="${LANE_NAME}-$group"
  shift 2
fi

# Generated jobs pass pytest node IDs after -- in place of the group directory.
if [ "${1:-}" = "--" ]; then
  shift
  if [ "$#" -eq 0 ] || [[ "$1" = -* ]]; then
    echo "-- requires at least one test node ID" >&2
    exit 2
  fi
  paths=()
fi

args=(
  "${paths[@]}"
  -m model_compile
  --model-compile
  -x
  -v
  --durations 25
)

status=0
run_pytest "${args[@]}" "$@" || status=$?
# pytest returns 5 when no tests match; the remaining group can be empty.
if [ "$group" = "others" ] && [ "$status" -eq 5 ]; then
  echo "No e2e tests outside the named groups."
  exit 0
fi
exit "$status"
