from __future__ import annotations

import numpy as np
import torch

from unmasking_order.evaluation.answers import find_subsequence
from unmasking_order.models.llada import (
    MASK_ID,
    answer_logprob_from_logits,
    batched,
    encode,
    model_logits,
    sample_positions,
)


def locate_answer_positions(tokenizer, response_ids: list[int], answer_text: str | None, target_last_n: int = 1) -> list[int]:
    """Find answer token positions inside a response, falling back to the final tokens."""
    if answer_text:
        answer_ids = encode(tokenizer, str(answer_text))
        start = find_subsequence(response_ids, answer_ids, from_end=True)
        if start is not None:
            return list(range(start, start + len(answer_ids)))
    target_last_n = max(1, min(target_last_n, len(response_ids)))
    return list(range(len(response_ids) - target_last_n, len(response_ids)))


def compute_causal_importance_for_ids(
    model,
    prompt_ids: list[int],
    response_ids: list[int],
    answer_positions: list[int],
    device: str,
    batch_size: int = 8,
    max_positions: int | None = 50,
    seed: int = 0,
) -> tuple[np.ndarray, list[int]]:
    """Mask answer tokens, then additionally mask sampled reasoning tokens and measure answer log-prob drop."""
    prompt_len = len(prompt_ids)
    resp_len = len(response_ids)
    answer_set = set(answer_positions)
    ablation_positions = sample_positions(resp_len, answer_set, max_positions=max_positions, seed=seed)

    baseline_input = prompt_ids + response_ids.copy()
    for pos in answer_positions:
        baseline_input[prompt_len + pos] = MASK_ID

    baseline_tensor = torch.tensor([baseline_input], device=device)
    with torch.no_grad():
        baseline_logits = model_logits(model, baseline_tensor)
    baseline = answer_logprob_from_logits(baseline_logits, response_ids, prompt_len, answer_positions)[0]

    importance = np.full(resp_len, np.nan, dtype=np.float32)
    for positions in batched(ablation_positions, batch_size):
        batch_inputs = []
        for pos in positions:
            ablated = baseline_input.copy()
            ablated[prompt_len + pos] = MASK_ID
            batch_inputs.append(ablated)
        batch_tensor = torch.tensor(batch_inputs, device=device)
        with torch.no_grad():
            logits = model_logits(model, batch_tensor)
        ablated_logprobs = answer_logprob_from_logits(logits, response_ids, prompt_len, answer_positions)
        drops = (baseline - ablated_logprobs).detach().float().cpu().numpy()
        for pos, value in zip(positions, drops):
            importance[pos] = float(value)

    return importance, ablation_positions
