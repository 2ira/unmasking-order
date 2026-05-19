from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from unmasking_order.data import load_experiment_dataset
from unmasking_order.evaluation.answers import exact_match, extract_gsm8k_answer
from unmasking_order.experiments.exp2.compute_orderings import compute_orderings
from unmasking_order.generation import generate_dynamic_confidence, generate_with_oracle_ordering
from unmasking_order.models.llada import encode, load_llada


DEFAULT_STRATEGIES = [
    "confidence_static",
    "confidence_dynamic",
    "ar",
    "low_entropy_first",
    "logic_role",
    "low_causal_first",
    "high_causal_first",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate oracle unmasking orderings on GSM8K.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--strategies", default=",".join(DEFAULT_STRATEGIES), help="Comma-separated strategy list or 'all'.")
    parser.add_argument("--causal-batch-size", type=int, default=8)
    parser.add_argument("--max-causal-positions", type=int, default=0, help="<=0 computes all non-answer positions.")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--output-dir", default="results/exp2/gsm8k")
    args = parser.parse_args()

    strategies = DEFAULT_STRATEGIES if args.strategies == "all" else [item.strip() for item in args.strategies.split(",") if item.strip()]
    include_causal = any("causal" in strategy for strategy in strategies)
    samples = load_experiment_dataset("gsm8k", args.split, args.limit, args.dataset_id, args.dataset_config)
    model, tokenizer = load_llada(args.model, args.device, args.dtype)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "predictions.jsonl"

    rows = []
    with jsonl_path.open("w") as fout:
        for sample_idx, sample in enumerate(tqdm(samples, desc="gsm8k_eval")):
            prompt_ids = encode(tokenizer, sample.prompt_text)
            response_ids = encode(tokenizer, sample.response_text)
            orderings = compute_orderings(
                model,
                tokenizer,
                prompt_ids,
                response_ids,
                sample.answer_text,
                args.device,
                include_causal=include_causal,
                causal_batch_size=args.causal_batch_size,
                max_causal_positions=None if args.max_causal_positions <= 0 else args.max_causal_positions,
                seed=sample_idx,
            )
            for strategy in strategies:
                if strategy == "confidence_dynamic":
                    generated_ids = generate_dynamic_confidence(
                        model,
                        prompt_ids,
                        len(response_ids),
                        args.device,
                        greedy=not args.sample,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                else:
                    if strategy not in orderings:
                        raise ValueError(f"Strategy {strategy!r} was not computed. Available: {sorted(orderings)}")
                    generated_ids = generate_with_oracle_ordering(
                        model,
                        prompt_ids,
                        len(response_ids),
                        orderings[strategy],
                        args.device,
                        greedy=not args.sample,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                pred_answer = extract_gsm8k_answer(text)
                correct = exact_match(pred_answer, sample.answer_text)
                row = {
                    "sample_id": sample.sample_id,
                    "strategy": strategy,
                    "target_answer": sample.answer_text,
                    "pred_answer": pred_answer,
                    "correct": correct,
                    "generated_text": text,
                }
                rows.append(row)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()

    df = pd.DataFrame(rows)
    summary = df.groupby("strategy")["correct"].agg(["mean", "sum", "count"]).reset_index()
    summary = summary.rename(columns={"mean": "accuracy", "sum": "correct", "count": "n"})
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.sort_values("accuracy", ascending=False).to_string(index=False))
    print(f"Wrote predictions to {jsonl_path}")


if __name__ == "__main__":
    main()
