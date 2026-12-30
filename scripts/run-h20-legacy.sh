#!/usr/bin/env bash
# Start a local, single-device server. Service-level deployment is out of scope.
set -euo pipefail
: "${IMAGE:?Set IMAGE to the packed Qwen4 FP8 .h8 file}"
: "${MODEL:?Set MODEL to the Qwen4 model directory with tokenizer}"
BIN=${BIN:-target/release/perence-h100}
PORT=${PORT:-8000}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PERENCE_H20_LATENCY=${PERENCE_H20_LATENCY:-1}
export PERENCE_H20_FINAL_ATTN=${PERENCE_H20_FINAL_ATTN:-1}
export PERENCE_H20_DENSE_PREFIX=${PERENCE_H20_DENSE_PREFIX:-1}
export PERENCE_H20_INTERLEAVE_VISION=${PERENCE_H20_INTERLEAVE_VISION:-0}
exec "$BIN" "$IMAGE" "$MODEL" --host 127.0.0.1 --port "$PORT" --prefixes 0 --kv-dtype fp8 "$@"
