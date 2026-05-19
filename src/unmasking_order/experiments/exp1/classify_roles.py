from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

from unmasking_order.data import load_experiment_dataset
from unmasking_order.metrics.roles import classify_token_role
from unmasking_order.models.llada import decode_token, encode


def classify_roles_for_sample(tokenizer, response_text: str, code_mode: bool = False) -> list[dict]:
    response_ids = encode(tokenizer, response_text)
    token_texts = [decode_token(tokenizer, token_id) for token_id in response_ids]
    rows = []
    running = ""
    for pos, (token_id, token_text) in enumerate(zip(response_ids, token_texts)):
        context_after = "".join(token_texts[pos + 1 : pos + 8])
        role = classify_token_role(token_text, running[-80:], context_after, code_mode=code_mode)
        running += token_text
        rows.append({"token_pos": pos, "token_id": int(token_id), "token_text": token_text, "role": role})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify response tokens into coarse logical/code roles.")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500", "math", "mbpp"])
    parser.add_argument("--split", default="train[:500]")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--tokenizer", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--output", default="data/processed/exp1/roles_gsm8k.csv")
    args = parser.parse_args()

    samples = load_experiment_dataset(args.dataset, args.split, args.limit, args.dataset_id, args.dataset_config)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    all_rows = []
    for sample in tqdm(samples, desc="roles"):
        rows = classify_roles_for_sample(tokenizer, sample.response_text, code_mode=sample.dataset == "mbpp")
        for row in rows:
            row.update({"sample_id": sample.sample_id, "dataset": sample.dataset})
        all_rows.extend(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output, index=False)
    print(f"Wrote {len(all_rows)} rows to {output}")


if __name__ == "__main__":
    main()
