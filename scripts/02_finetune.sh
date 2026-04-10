#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL:?BASE_MODEL is required}"
: "${TRAIN_FILE:=/data/samples/conversation/conversation_train_v1.jsonl}"
: "${VALID_FILE:=/data/samples/conversation/conversation_valid_v1.jsonl}"
: "${OUTPUT_DIR:=/outputs}"

: "${EPOCHS:=3}"
: "${BATCH_SIZE:=2}"
: "${LR:=2e-4}"
: "${MAX_LENGTH:=1024}"
: "${GRAD_ACCUM:=8}"
: "${LORA_R:=16}"
: "${LORA_ALPHA:=32}"
: "${LORA_DROPOUT:=0.05}"

echo "[2/3] LoRA fine-tuning start"
python3 /workspace/src/train_lora.py \
  --model_name "${BASE_MODEL}" \
  --train_file "${TRAIN_FILE}" \
  --valid_file "${VALID_FILE}" \
  --output_dir "${OUTPUT_DIR}/checkpoints" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --max_length "${MAX_LENGTH}" \
  --grad_accum "${GRAD_ACCUM}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --use_4bit
