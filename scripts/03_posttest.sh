#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL:?BASE_MODEL is required}"
: "${TEST_FILE:=/data/samples/conversation/conversation_test_v1.jsonl}"
: "${MAX_SAMPLES:=0}"
: "${OUTPUT_DIR:=/outputs}"
: "${ADAPTER_PATH:=/outputs/checkpoints/adapter-final}"

mkdir -p "${OUTPUT_DIR}/reports"

echo "[3/3] Post-finetuning test with adapter: ${ADAPTER_PATH}"
python3 /workspace/src/evaluate_model.py \
  --model_name "${BASE_MODEL}" \
  --adapter_path "${ADAPTER_PATH}" \
  --test_file "${TEST_FILE}" \
  --report_file "${OUTPUT_DIR}/reports/posttest_report.json" \
  --max_samples "${MAX_SAMPLES}" \
  --use_4bit
