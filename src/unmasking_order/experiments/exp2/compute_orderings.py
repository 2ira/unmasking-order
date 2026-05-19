from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from unmasking_order.data import load_experiment_dataset
from unmasking_order.metrics.causal import compute_causal_importance_for_ids, locate_answer_positions
from unmasking_order.metrics.roles import classify_token_role, role_priority
from unmasking_order.models.llada import MASK_ID, confidence_from_logits, decode_token, encode, entropy_from_logits, load_llada, model_logits


@torch.no_grad()
def compute_noncausal_orderings(model, tokenizer, prompt_ids: Sequence[int], response_ids: Sequence[int], device: str, code_mode: bool = False) -> dict[str, list[int]]:
    response_ids = list(response_ids)
    prompt_ids = list(prompt_ids)
    resp_len = len(response_ids)
    prompt_len = len(prompt_ids)
    full_mask = torch.tensor([prompt_ids + [MASK_ID] * resp_len], device=device)
    logits = model_logits(model, full_mask)[0, prompt_len : prompt_len + resp_len]
    confidence = confidence_from_logits(logits)
    entropy = entropy_from_logits(logits)

    token_texts = [decode_token(tokenizer, token_id) for token_id in response_ids]
    priorities = []
    running = ""
    for idx, token_text in enumerate(token_texts):
        context_after = "".join(token_texts[idx + 1 : idx + 8])
        priorities.append(role_priority(classify_token_role(token_text, running[-80:], context_after, code_mode=code_mode)))
        running += token_text

    return {
        "confidence_static": confidence.argsort(descending=True).detach().cpu().tolist(),
        "ar": list(range(resp_len)),
        "low_entropy_first": entropy.argsort(descending=False).detach().cpu().tolist(),
        "logic_role": sorted(range(resp_len), key=lambda idx: (priorities[idx], idx)),
    }


def causal_orders_from_importance(causal_importance: np.ndarray, answer_positions: Sequence[int]) -> dict[str, list[int]]:
    values = causal_importance.astype(np.float64).copy()
    finite = values[np.isfinite(values)]
    fill = float(np.median(finite)) if finite.size else 0.0
    values[~np.isfinite(values)] = fill
    if values.size:
        answer_value = float(np.nanmax(values) + 1e-6)
        for pos in answer_positions:
            values[int(pos)] = answer_value
    return {
        "low_causal_first": np.argsort(values).astype(int).tolist(),
        "high_causal_first": np.argsort(-values).astype(int).tolist(),
    }


def compute_orderings(
    model,
    tokenizer,
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    answer_text: str | None,
    device: str,
    include_causal: bool = True,
    causal_batch_size: int = 8,
    max_causal_positions: int | None = None,
    seed: int = 0,
    target_last_n: int = 1,
    code_mode: bool = False,
) -> dict[str, list[int]]:
    response_ids = list(response_ids)
    orders = compute_noncausal_orderings(model, tokenizer, prompt_ids, response_ids, device, code_mode=code_mode)
    if include_causal:
        answer_positions = locate_answer_positions(tokenizer, response_ids, answer_text, target_last_n=target_last_n)
        causal_importance, _ = compute_causal_importance_for_ids(
            model,
            list(prompt_ids),
            response_ids,
            answer_positions,
            device=device,
            batch_size=causal_batch_size,
            max_positions=max_causal_positions,
            seed=seed,
        )
        orders.update(causal_orders_from_importance(causal_importance, answer_positions))
    return orders


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute oracle position orderings for one dataset sample.")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500", "math", "mbpp"])
    parser.add_argument("--split", default="train[:1]")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--causal-batch-size", type=int, default=8)
    parser.add_argument("--max-causal-positions", type=int, default=0, help="<=0 computes all non-answer positions.")
    parser.add_argument("--skip-causal", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    samples = load_experiment_dataset(args.dataset, args.split, limit=args.sample_index + 1, dataset_id=args.dataset_id, dataset_config=args.dataset_config)
    sample = samples[args.sample_index]
    model, tokenizer = load_llada(args.model, args.device, args.dtype)
    prompt_ids = encode(tokenizer, sample.prompt_text)
    response_ids = encode(tokenizer, sample.response_text)
    orders = compute_orderings(
        model,
        tokenizer,
        prompt_ids,
        response_ids,
        sample.answer_text,
        args.device,
        include_causal=not args.skip_causal,
        causal_batch_size=args.causal_batch_size,
        max_causal_positions=None if args.max_causal_positions <= 0 else args.max_causal_positions,
        code_mode=sample.dataset == "mbpp",
    )
    payload = {"sample_id": sample.sample_id, "response_length": len(response_ids), "orderings": orders}
    text = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
