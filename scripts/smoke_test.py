import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/unmasking_order_mpl")
os.environ.setdefault("HF_HOME", "/private/tmp/unmasking_order_hf")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/unmasking_order_cache")

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from unmasking_order.evaluation.answers import exact_match, extract_gsm8k_answer, find_subsequence, normalize_number
from unmasking_order.analysis import merge_metric_frames
from unmasking_order.metrics.roles import classify_token_role, role_priority


def main() -> None:
    assert extract_gsm8k_answer("some reasoning #### 1,234") == "1234"
    assert extract_gsm8k_answer("answer is 42.") == "42"
    assert exact_match("1,234", "1234")
    assert normalize_number("42.0") == "42"
    assert find_subsequence([1, 2, 3, 2, 3], [2, 3], from_end=True) == 3

    assert classify_token_role("=") == "operator"
    assert classify_token_role("therefore") == "connective"
    assert classify_token_role("123") == "number"
    assert classify_token_role("return", code_mode=True) == "control_flow"
    assert role_priority("operator") > role_priority("template")

    entropy = pd.DataFrame(
        [
            {"sample_id": "s0", "dataset": "gsm8k", "token_pos": 0, "token_id": 1, "token_text": " 2", "entropy": 0.5},
            {"sample_id": "s0", "dataset": "gsm8k", "token_pos": 1, "token_id": 2, "token_text": " =", "entropy": 0.1},
        ]
    )
    roles = pd.DataFrame(
        [
            {"sample_id": "s0", "dataset": "gsm8k", "token_pos": 0, "token_id": 1, "token_text": " 2", "role": "number"},
            {"sample_id": "s0", "dataset": "gsm8k", "token_pos": 1, "token_id": 2, "token_text": " =", "role": "operator"},
        ]
    )
    merged = merge_metric_frames([entropy, roles])
    assert list(merged["role"]) == ["number", "operator"]
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
