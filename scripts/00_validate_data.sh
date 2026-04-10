#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_FILE:=/data/samples/conversation/conversation_train_v1.jsonl}"
: "${VALID_FILE:=/data/samples/conversation/conversation_valid_v1.jsonl}"
: "${TEST_FILE:=/data/samples/conversation/conversation_test_v1.jsonl}"
: "${SPLIT_MANIFEST:=/data/split_manifest_v1.json}"

echo "[0/3] Validate dataset schema/splits"

if [[ -f "${SPLIT_MANIFEST}" ]]; then
  python3 /workspace/src/validate_dataset.py \
    --train_file "${TRAIN_FILE}" \
    --valid_file "${VALID_FILE}" \
    --test_file "${TEST_FILE}" \
    --split_manifest "${SPLIT_MANIFEST}"
else
  echo "Split manifest not found (${SPLIT_MANIFEST}), running schema-only validation."
  python3 /workspace/src/validate_dataset.py \
    --train_file "${TRAIN_FILE}" \
    --valid_file "${VALID_FILE}" \
    --test_file "${TEST_FILE}"
fi
