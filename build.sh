#!/usr/bin/env bash
set -euo pipefail

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

IMAGE_NAME="${IMAGE_NAME:-llama31-voicephish:latest}"

echo "Building Docker image: ${IMAGE_NAME}"
docker build -t "${IMAGE_NAME}" .
echo "Build completed: ${IMAGE_NAME}"
