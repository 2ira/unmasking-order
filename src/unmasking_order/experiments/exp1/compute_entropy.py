from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from unmasking_order.data import load_experiment_dataset
from unmasking_order.models.llada import MASK_ID, decode_token, encode, entropy_from_logits, load_llada, model_logits


def compute_entropy_for_sample(model, tokenizer, prompt_text: str, response_text: str, device: str) -> list[dict]:
    prompt_ids = encode(tokenizer, prompt_text)
    response_ids = encode(tokenizer, response_text)
    input_ids = torch.tensor([prompt_ids + [MASK_ID] * len(response_ids)], device=device)
    with torch.no_grad():
        logits = model_logits(model, input_ids)
    entropy = entropy_from_logits(logits[0, len(prompt_ids) : len(prompt_ids) + len(response_ids)]).detach().cpu().numpy()
    rows = []
    for pos, (token_id, value) in enumerate(zip(response_ids, entropy)):
        rows.append(
            {
                "token_pos": pos,
                "token_id": int(token_id),
                "token_text": decode_token(tokenizer, token_id),
                "entropy": float(value),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute fully masked-response LLaDA token entropy.")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500", "math", "mbpp"])
    parser.add_argument("--split", default="train[:500]")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--output", default="data/processed/exp1/entropy_gsm8k.csv")
    args = parser.parse_args()

    samples = load_experiment_dataset(args.dataset, args.split, args.limit, args.dataset_id, args.dataset_config)
    model, tokenizer = load_llada(args.model, args.device, args.dtype)
    all_rows = []
    for sample in tqdm(samples, desc="entropy"):
        rows = compute_entropy_for_sample(model, tokenizer, sample.prompt_text, sample.response_text, args.device)
        for row in rows:
            row.update({"sample_id": sample.sample_id, "dataset": sample.dataset})
        all_rows.extend(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output, index=False)
    print(f"Wrote {len(all_rows)} rows to {output}")


if __name__ == "__main__":
    main()
