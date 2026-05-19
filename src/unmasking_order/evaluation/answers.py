import math
import re
from collections.abc import Sequence
from typing import Any


GSM8K_ANSWER_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def normalize_number(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.strip().replace(",", "")
    cleaned = cleaned.rstrip(".")
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    if math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def extract_gsm8k_answer(text: str) -> str | None:
    match = GSM8K_ANSWER_RE.search(text)
    if match:
        return normalize_number(match.group(1))
    numbers = NUMBER_RE.findall(text)
    return normalize_number(numbers[-1]) if numbers else None


def extract_math_answer(solution: str, fallback_answer: Any = None) -> str | None:
    if fallback_answer is not None and str(fallback_answer).strip():
        return str(fallback_answer).strip()
    boxed = BOXED_RE.findall(solution or "")
    if boxed:
        return boxed[-1].strip()
    numbers = NUMBER_RE.findall(solution or "")
    return normalize_number(numbers[-1]) if numbers else None


def exact_match(prediction: str | None, target: str | None) -> bool:
    if prediction is None or target is None:
        return False
    pred_norm = normalize_number(prediction)
    target_norm = normalize_number(target)
    if pred_norm is not None and target_norm is not None:
        return pred_norm == target_norm
    return str(prediction).strip() == str(target).strip()


def find_subsequence(sequence: Sequence[int], subsequence: Sequence[int], from_end: bool = True) -> int | None:
    if not subsequence or len(subsequence) > len(sequence):
        return None
    starts = range(len(sequence) - len(subsequence), -1, -1) if from_end else range(len(sequence) - len(subsequence) + 1)
    for start in starts:
        if list(sequence[start : start + len(subsequence)]) == list(subsequence):
            return start
    return None


def extract_text_from_model_output(tokenizer: Any, token_ids: Sequence[int]) -> str:
    return tokenizer.decode(list(token_ids), skip_special_tokens=True)
