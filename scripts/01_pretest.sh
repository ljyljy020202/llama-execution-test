#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL:?BASE_MODEL is required}"
: "${TEST_FILE:=/data/samples/conversation/conversation_test_v1.jsonl}"
: "${MAX_SAMPLES:=0}"
: "${OUTPUT_DIR:=/outputs}"

mkdir -p "${OUTPUT_DIR}/reports"

echo "[1/3] Pre-finetuning test with base model: ${BASE_MODEL}"
python3 /workspace/src/evaluate_model.py \
  --model_name "${BASE_MODEL}" \
  --test_file "${TEST_FILE}" \
  --report_file "${OUTPUT_DIR}/reports/pretest_report.json" \
  --max_samples "${MAX_SAMPLES}" \
  --use_4bit
