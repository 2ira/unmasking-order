from __future__ import annotations

import pandas as pd

MERGE_KEYS = ["sample_id", "dataset", "token_pos", "token_id", "token_text"]


def merge_metric_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Outer-join token-level metric frames on shared token identity columns."""
    if not frames:
        raise ValueError("frames must not be empty")
    merged = frames[0]
    for frame in frames[1:]:
        join_keys = [key for key in MERGE_KEYS if key in merged.columns and key in frame.columns]
        merged = merged.merge(frame, on=join_keys, how="outer")
    return merged.sort_values(["sample_id", "token_pos"])
