import re
from typing import Dict, Tuple

PROMPT_TEMPLATE = (
    "당신은 통화 보이스피싱 위험도 분류기입니다.\\n"
    "입력 문장을 보고 아래 라벨 중 하나만 답하세요: SAFE 또는 FRAUD.\\n\\n"
    "[통화 발화]\\n{text}\\n\\n"
    "[정답 형식] SAFE 또는 FRAUD"
)


def normalize_label(value: str) -> str:
    if value is None:
        return ""
    s = str(value).strip().upper()
    if s in {"FRAUD", "PHISHING", "SCAM", "1", "RISK", "HIGH"}:
        return "FRAUD"
    if s in {"SAFE", "NORMAL", "0", "LOW"}:
        return "SAFE"

    if re.search(r"FRAUD|PHISH|SCAM", s):
        return "FRAUD"
    if re.search(r"SAFE|NORMAL", s):
        return "SAFE"
    return ""


def parse_prediction(text: str) -> str:
    s = text.strip().upper()
    if "FRAUD" in s or "PHISH" in s or "SCAM" in s:
        return "FRAUD"
    if "SAFE" in s or "NORMAL" in s:
        return "SAFE"
    return ""


def calc_binary_metrics(y_true, y_pred) -> Dict[str, float]:
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t in {"SAFE", "FRAUD"}]
    if not pairs:
        return {
            "accuracy": 0.0,
            "precision_fraud": 0.0,
            "recall_fraud": 0.0,
            "f1_fraud": 0.0,
            "support": 0,
        }

    t_vals = [1 if t == "FRAUD" else 0 for t, _ in pairs]
    p_vals = [1 if p == "FRAUD" else 0 for _, p in pairs]

    tp = sum(1 for t, p in zip(t_vals, p_vals) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(t_vals, p_vals) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(t_vals, p_vals) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(t_vals, p_vals) if t == 1 and p == 0)

    total = len(pairs)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy": accuracy,
        "precision_fraud": precision,
        "recall_fraud": recall,
        "f1_fraud": f1,
        "support": total,
    }


def make_prompt(text: str) -> str:
    return PROMPT_TEMPLATE.format(text=text)
