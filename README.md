# Llama 3.1 LoRA Fine-tuning Execution (Docker + CUDA 12.8)

졸업 프로젝트(통화 STT 기반 보이스피싱 위험도 탐지)를 위해, 아래 3단계를 **도커에서 일괄 실행**할 수 있는 실행 프로젝트입니다.

1. 파인튜닝 전(Base Llama 3.1) 테스트
2. LoRA 파인튜닝
3. 파인튜닝 후(LoRA Adapter 적용) 동일 테스트

## 1) 프로젝트 구조

```text
.
├── Dockerfile
├── requirements.txt
├── build.sh
├── run.sh
├── .env.example
├── scripts/
│   ├── 01_pretest.sh
│   ├── 02_finetune.sh
│   ├── 03_posttest.sh
│   └── run_all_inside_container.sh
└── src/
    ├── common.py
    ├── evaluate_model.py
    └── train_lora.py
```

## 2) 데이터 준비 (외부 경로 마운트)

연구실 PC의 임의 경로에 데이터 파일을 두고, `.env`의 `HOST_DATA_DIR`에 경로를 넣어 마운트합니다.

예시:

```text
/absolute/path/to/datasets/
├── train.jsonl
├── valid.jsonl
└── test.jsonl
```

각 JSONL line 예시:

```json
{"text": "엄마 나 휴대폰 고장나서 번호 바뀌었어 송금해줘", "label": "FRAUD"}
{"text": "오늘 저녁 뭐 먹을까?", "label": "SAFE"}
```

`label`은 `SAFE`/`FRAUD` 기준을 권장합니다. (내부적으로 일부 동의어는 매핑)

## 3) 사전 준비

1. NVIDIA Driver + Docker + NVIDIA Container Toolkit 설치
2. Hugging Face에서 Llama 3.1 접근 권한 승인
3. `.env` 작성

```bash
cp .env.example .env
```

`.env` 필수 항목:

```bash
HF_TOKEN=hf_xxx
BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct
HOST_DATA_DIR=/absolute/path/to/datasets
HOST_OUTPUT_DIR=/absolute/path/to/outputs
```

선택 항목(기본값 있음):

```bash
IMAGE_NAME=llama31-voicephish:latest
TRAIN_FILE=/data/train.jsonl
VALID_FILE=/data/valid.jsonl
TEST_FILE=/data/test.jsonl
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

## 4) 실행 방법

### 4-1. 도커 이미지 빌드

```bash
./build.sh
```

### 4-2. 전체 파이프라인 한 번에 실행

```bash
./run.sh all
```

### 4-3. 단계별 실행

```bash
./run.sh pretest
./run.sh finetune
./run.sh posttest
```

## 5) 결과물

`HOST_OUTPUT_DIR` 아래에 저장됩니다.

```text
outputs/
├── checkpoints/
│   └── adapter-final/              # LoRA adapter
└── reports/
    ├── pretest_report.json         # 학습 전 테스트 리포트
    └── posttest_report.json        # 학습 후 테스트 리포트
```

리포트의 주요 metric:

- `accuracy`
- `precision_fraud`
- `recall_fraud`
- `f1_fraud`

## 6) 참고 및 주의사항

- 본 스크립트는 **Causal LM 생성 결과에서 SAFE/FRAUD를 파싱**하는 방식으로 평가합니다.
- Llama 3.1 8B 기준, GPU 메모리에 따라 `BATCH_SIZE`, `MAX_LENGTH`, `GRAD_ACCUM` 조정이 필요할 수 있습니다.
- 접근 권한이 없는 Hugging Face 토큰이면 모델 다운로드가 실패합니다.
- 연구실 환경에서 반복 실행 시, Hugging Face 캐시(`~/.cache/huggingface`)를 재사용하므로 재다운로드 시간을 줄일 수 있습니다.
