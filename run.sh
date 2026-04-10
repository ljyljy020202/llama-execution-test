#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"

if [[ ! -f .env ]]; then
  echo "[ERROR] .env file not found."
  echo "Copy .env.example to .env and fill values first."
  exit 1
fi

set -a
source .env
set +a

: "${IMAGE_NAME:=llama31-voicephish:latest}"
: "${BASE_MODEL:?BASE_MODEL is required in .env}"
: "${HF_TOKEN:?HF_TOKEN is required in .env}"
: "${HOST_DATA_DIR:?HOST_DATA_DIR is required in .env}"
: "${HOST_OUTPUT_DIR:?HOST_OUTPUT_DIR is required in .env}"

if [[ ! -d "${HOST_DATA_DIR}" ]]; then
  echo "[ERROR] HOST_DATA_DIR does not exist: ${HOST_DATA_DIR}"
  exit 1
fi

mkdir -p "${HOST_OUTPUT_DIR}"
mkdir -p "${HOME}/.cache/huggingface"

case "${MODE}" in
  all)      CONTAINER_SCRIPT="/workspace/scripts/run_all_inside_container.sh" ;;
  validate) CONTAINER_SCRIPT="/workspace/scripts/00_validate_data.sh" ;;
  pretest)  CONTAINER_SCRIPT="/workspace/scripts/01_pretest.sh" ;;
  finetune) CONTAINER_SCRIPT="/workspace/scripts/02_finetune.sh" ;;
  posttest) CONTAINER_SCRIPT="/workspace/scripts/03_posttest.sh" ;;
  *)
    echo "Usage: ./run.sh [all|validate|pretest|finetune|posttest]"
    exit 1
    ;;
esac

echo "Running mode: ${MODE}"
echo "Base model : ${BASE_MODEL}"
echo "Data dir   : ${HOST_DATA_DIR} -> /data"
echo "Output dir : ${HOST_OUTPUT_DIR} -> /outputs"

docker run --rm --gpus all --ipc=host \
  -e HF_TOKEN="${HF_TOKEN}" \
  -e HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}" \
  -e BASE_MODEL="${BASE_MODEL}" \
  -e TRAIN_FILE="${TRAIN_FILE:-/data/samples/conversation/conversation_train_v1.jsonl}" \
  -e VALID_FILE="${VALID_FILE:-/data/samples/conversation/conversation_valid_v1.jsonl}" \
  -e TEST_FILE="${TEST_FILE:-/data/samples/conversation/conversation_test_v1.jsonl}" \
  -e SPLIT_MANIFEST="${SPLIT_MANIFEST:-/data/split_manifest_v1.json}" \
  -e OUTPUT_DIR="/outputs" \
  -e MAX_SAMPLES="${MAX_SAMPLES:-0}" \
  -e EPOCHS="${EPOCHS:-3}" \
  -e BATCH_SIZE="${BATCH_SIZE:-2}" \
  -e LR="${LR:-2e-4}" \
  -e MAX_LENGTH="${MAX_LENGTH:-1024}" \
  -e GRAD_ACCUM="${GRAD_ACCUM:-8}" \
  -e LORA_R="${LORA_R:-16}" \
  -e LORA_ALPHA="${LORA_ALPHA:-32}" \
  -e LORA_DROPOUT="${LORA_DROPOUT:-0.05}" \
  -e ADAPTER_PATH="${ADAPTER_PATH:-/outputs/checkpoints/adapter-final}" \
  -v "${HOST_DATA_DIR}:/data" \
  -v "${HOST_OUTPUT_DIR}:/outputs" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  "${IMAGE_NAME}" \
  -lc "${CONTAINER_SCRIPT}"
