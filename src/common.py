import re
from typing import Dict


def normalize_label(value) -> str:
    if value is None:
        return ""
    s = str(value).strip().upper()
    if s in {"1", "FRAUD", "PHISHING", "SCAM", "RISK", "HIGH"}:
        return "1"
    if s in {"0", "SAFE", "NORMAL", "LOW"}:
        return "0"
    if re.search(r"FRAUD|PHISH|SCAM", s):
        return "1"
    if re.search(r"SAFE|NORMAL", s):
        return "0"
    return ""


def get_row_label(row: dict) -> str:
    for key in ("output", "target_label", "conversation_label"):
        if key in row:
            label = normalize_label(row.get(key))
            if label in {"0", "1"}:
                return label
    return ""


def parse_prediction(text: str) -> str:
    s = text.strip()
    m = re.search(r"\b([01])\b", s)
    if m:
        return m.group(1)
    s_upper = s.upper()
    if "FRAUD" in s_upper or "PHISH" in s_upper or "SCAM" in s_upper:
        return "1"
    if "SAFE" in s_upper or "NORMAL" in s_upper:
        return "0"
    return ""


def calc_binary_metrics(y_true, y_pred) -> Dict[str, float]:
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t in {"0", "1"}]
    if not pairs:
        return {
            "accuracy": 0.0,
            "precision_label_1": 0.0,
            "recall_label_1": 0.0,
            "f1_label_1": 0.0,
            "support": 0,
        }

    t_vals = [1 if t == "1" else 0 for t, _ in pairs]
    p_vals = [1 if p == "1" else 0 for _, p in pairs]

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
        "precision_label_1": precision,
        "recall_label_1": recall,
        "f1_label_1": f1,
        "support": total,
    }


def make_prompt(instruction: str, user_input: str) -> str:
    safe_instruction = (instruction or "").strip()
    safe_input = (user_input or "").strip()
    if not safe_instruction:
        safe_instruction = (
            "다음 통화 내용이 보이스피싱인지 정상인지 판단하라. "
            "보이스피싱이면 1, 정상이면 0만 출력하라."
        )
    return (
        f"{safe_instruction}\n\n"
        f"[입력]\n{safe_input}\n\n"
        "[정답 형식]\n0 또는 1"
    )
