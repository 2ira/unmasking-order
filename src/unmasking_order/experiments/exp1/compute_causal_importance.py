from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from unmasking_order.data import load_experiment_dataset
from unmasking_order.metrics.causal import compute_causal_importance_for_ids, locate_answer_positions
from unmasking_order.models.llada import decode_token, encode, load_llada


def compute_causal_importance_for_sample(
    model,
    tokenizer,
    prompt_text: str,
    response_text: str,
    answer_text: str | None,
    device: str,
    batch_size: int = 8,
    max_positions: int | None = 50,
    seed: int = 0,
    target_last_n: int = 1,
) -> list[dict]:
    prompt_ids = encode(tokenizer, prompt_text)
    response_ids = encode(tokenizer, response_text)
    answer_positions = locate_answer_positions(tokenizer, response_ids, answer_text, target_last_n=target_last_n)
    importance, ablation_positions = compute_causal_importance_for_ids(
        model,
        prompt_ids,
        response_ids,
        answer_positions,
        device=device,
        batch_size=batch_size,
        max_positions=max_positions,
        seed=seed,
    )
    rows = []
    answer_set = set(answer_positions)
    ablated_set = set(ablation_positions)
    for pos, token_id in enumerate(response_ids):
        rows.append(
            {
                "token_pos": pos,
                "token_id": int(token_id),
                "token_text": decode_token(tokenizer, token_id),
                "causal_importance": float(importance[pos]) if np.isfinite(importance[pos]) else np.nan,
                "is_answer_token": pos in answer_set,
                "was_ablated": pos in ablated_set,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute answer-causal token importance by batched single-token ablation.")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500", "math", "mbpp"])
    parser.add_argument("--split", default="train[:200]")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-positions", type=int, default=50, help="Sampled non-answer positions per response; <=0 means all.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-last-n", type=int, default=1)
    parser.add_argument("--output", default="data/processed/exp1/causal_importance_gsm8k.csv")
    args = parser.parse_args()

    max_positions = None if args.max_positions <= 0 else args.max_positions
    samples = load_experiment_dataset(args.dataset, args.split, args.limit, args.dataset_id, args.dataset_config)
    model, tokenizer = load_llada(args.model, args.device, args.dtype)
    all_rows = []
    for idx, sample in enumerate(tqdm(samples, desc="causal_importance")):
        rows = compute_causal_importance_for_sample(
            model,
            tokenizer,
            sample.prompt_text,
            sample.response_text,
            sample.answer_text,
            args.device,
            batch_size=args.batch_size,
            max_positions=max_positions,
            seed=args.seed + idx,
            target_last_n=args.target_last_n,
        )
        for row in rows:
            row.update({"sample_id": sample.sample_id, "dataset": sample.dataset})
        all_rows.extend(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output, index=False)
    print(f"Wrote {len(all_rows)} rows to {output}")


if __name__ == "__main__":
    main()
