# Llama 3.1 LoRA Fine-tuning Execution (Docker + CUDA 12.8)

졸업 프로젝트(통화 STT 기반 보이스피싱 위험도 탐지)를 위해 아래 파이프라인을 도커에서 실행합니다.

1. 데이터 스키마/분할 검증 (`split_manifest_v1.json` 포함)
2. 파인튜닝 전(Base Llama 3.1) 테스트
3. LoRA 파인튜닝
4. 파인튜닝 후(LoRA Adapter 적용) 동일 테스트

## 1) 프로젝트 구조

```text
.
├── Dockerfile
├── requirements.txt
├── build.sh
├── run.sh
├── .env.example
├── scripts/
│   ├── 00_validate_data.sh
│   ├── 01_pretest.sh
│   ├── 02_finetune.sh
│   ├── 03_posttest.sh
│   └── run_all_inside_container.sh
└── src/
    ├── common.py
    ├── validate_dataset.py
    ├── evaluate_model.py
    └── train_lora.py
```

## 2) 데이터 구조

`HOST_DATA_DIR` 아래에 아래 구조를 두는 것을 기준으로 작성했습니다.

```text
/absolute/path/to/datasets/
├── split_manifest_v1.json
└── samples/
    ├── conversation/
    │   ├── conversation_train_v1.jsonl
    │   ├── conversation_valid_v1.jsonl
    │   └── conversation_test_v1.jsonl
    └── prefix/
        ├── prefix_step5_train_v1.jsonl
        ├── prefix_step5_valid_v1.jsonl
        └── prefix_step5_test_v1.jsonl
```

JSONL 스키마(학습/평가 공통):

```json
{
  "sample_id": "conversation_200001",
  "sample_type": "conversation",
  "parent_conversation_id": 200001,
  "conversation_label": 1,
  "target_label": 1,
  "prefix_end_idx": null,
  "instruction": "다음 통화가 보이스피싱인지 정상인지 판단하라. 보이스피싱이면 1, 정상이면 0만 출력하라.",
  "input": "...",
  "output": "1"
}
```

`sample_type=prefix`인 경우 `prefix_end_idx`는 null 이 아니어야 하고,
`sample_type=conversation`인 경우 `prefix_end_idx`는 null 이어야 합니다.

## 3) split manifest 형식

`split_manifest_v1.json`

```json
{
  "train": [200177, 200188, 100431, 100432],
  "valid": [200501, 100601],
  "test": [200701, 100801]
}
```

검증 단계에서 각 split 파일의 `parent_conversation_id` 집합과 manifest를 비교합니다.

## 4) 사전 준비

1. NVIDIA Driver + Docker + NVIDIA Container Toolkit 설치
2. Hugging Face에서 Llama 3.1 접근 권한 승인
3. `.env` 작성

```bash
cp .env.example .env
```

필수값:

```bash
HF_TOKEN=hf_xxx
BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct
HOST_DATA_DIR=/absolute/path/to/datasets
HOST_OUTPUT_DIR=/absolute/path/to/outputs
```

기본값(필요시 수정):

```bash
IMAGE_NAME=llama31-voicephish:latest
TRAIN_FILE=/data/samples/conversation/conversation_train_v1.jsonl
VALID_FILE=/data/samples/conversation/conversation_valid_v1.jsonl
TEST_FILE=/data/samples/conversation/conversation_test_v1.jsonl
SPLIT_MANIFEST=/data/split_manifest_v1.json
MAX_SAMPLES=0
EPOCHS=3
BATCH_SIZE=2
LR=2e-4
MAX_LENGTH=1024
GRAD_ACCUM=8
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05
ADAPTER_PATH=/outputs/checkpoints/adapter-final
```

`prefix` 데이터로 학습/평가하고 싶다면 `.env`에서 아래 3개만 바꾸면 됩니다.

```bash
TRAIN_FILE=/data/samples/prefix/prefix_step5_train_v1.jsonl
VALID_FILE=/data/samples/prefix/prefix_step5_valid_v1.jsonl
TEST_FILE=/data/samples/prefix/prefix_step5_test_v1.jsonl
```

## 5) 실행 방법

### 5-1. 도커 이미지 빌드

```bash
./build.sh
```

### 5-2. 전체 파이프라인 실행

```bash
./run.sh all
```

### 5-3. 단계별 실행

```bash
./run.sh validate
./run.sh pretest
./run.sh finetune
./run.sh posttest
```

## 6) 결과물

`HOST_OUTPUT_DIR` 아래에 저장됩니다.

```text
outputs/
├── checkpoints/
│   └── adapter-final/
└── reports/
    ├── pretest_report.json
    └── posttest_report.json
```

리포트 주요 metric:

- `accuracy`
- `precision_label_1`
- `recall_label_1`
- `f1_label_1`

## 7) 참고사항

- 평가는 생성 결과에서 `0`/`1`을 파싱해 계산합니다.
- 학습 시 `instruction + input`을 프롬프트로 사용하고 `output`(fallback: `target_label`, `conversation_label`)을 정답으로 사용합니다.
- Llama 3.1 8B는 GPU 메모리 상황에 따라 `BATCH_SIZE`, `MAX_LENGTH`, `GRAD_ACCUM` 조정이 필요합니다.
