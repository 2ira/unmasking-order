from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from unmasking_order.analysis import merge_metric_frames
from unmasking_order.data import load_experiment_dataset
from unmasking_order.experiments.exp1.classify_roles import classify_roles_for_sample
from unmasking_order.experiments.exp1.compute_ar_difficulty import compute_ar_difficulty_for_sample
from unmasking_order.experiments.exp1.compute_causal_importance import compute_causal_importance_for_sample
from unmasking_order.experiments.exp1.compute_entropy import compute_entropy_for_sample
from unmasking_order.models.llada import load_ar_teacher, load_llada


DEFAULT_SPLITS = {
    "gsm8k": "train[:200]",
    "math500": "test[:200]",
    "mbpp": "test[:200]",
}


def compute_dataset_metrics(args, dataset_name: str, llada_model, llada_tokenizer, ar_model=None, ar_tokenizer=None, target_tokenizer=None) -> pd.DataFrame:
    split = args.splits.get(dataset_name, DEFAULT_SPLITS[dataset_name])
    samples = load_experiment_dataset(dataset_name, split=split, limit=args.limit)
    frames = {"entropy": [], "roles": [], "causal": [], "ar": []}

    for idx, sample in enumerate(tqdm(samples, desc=f"{dataset_name}_metrics")):
        entropy_rows = compute_entropy_for_sample(llada_model, llada_tokenizer, sample.prompt_text, sample.response_text, args.device)
        role_rows = classify_roles_for_sample(llada_tokenizer, sample.response_text, code_mode=sample.dataset == "mbpp")
        causal_rows = compute_causal_importance_for_sample(
            llada_model,
            llada_tokenizer,
            sample.prompt_text,
            sample.response_text,
            sample.answer_text,
            args.device,
            batch_size=args.causal_batch_size,
            max_positions=None if args.max_causal_positions <= 0 else args.max_causal_positions,
            seed=args.seed + idx,
            target_last_n=args.target_last_n,
        )
        for rows, key in [(entropy_rows, "entropy"), (role_rows, "roles"), (causal_rows, "causal")]:
            for row in rows:
                row.update({"sample_id": sample.sample_id, "dataset": sample.dataset})
            frames[key].extend(rows)

        if ar_model is not None and ar_tokenizer is not None and target_tokenizer is not None:
            ar_rows = compute_ar_difficulty_for_sample(ar_model, ar_tokenizer, target_tokenizer, sample.prompt_text, sample.response_text, args.device)
            for row in ar_rows:
                row.update({"sample_id": sample.sample_id, "dataset": sample.dataset})
            frames["ar"].extend(ar_rows)

    metric_frames = [pd.DataFrame(rows) for rows in frames.values() if rows]
    return merge_metric_frames(metric_frames)


def parse_splits(raw: str | None) -> dict[str, str]:
    splits = DEFAULT_SPLITS.copy()
    if not raw:
        return splits
    for item in raw.split(","):
        if not item.strip():
            continue
        name, split = item.split("=", 1)
        splits[name.strip()] = split.strip()
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp1-style metrics across GSM8K, MATH-500, and MBPP.")
    parser.add_argument("--datasets", default="gsm8k,math500,mbpp")
    parser.add_argument("--splits", default=None, help="Optional comma list like gsm8k=train[:50],math500=test[:50].")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--llada-model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--ar-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--skip-ar", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--causal-batch-size", type=int, default=8)
    parser.add_argument("--max-causal-positions", type=int, default=50)
    parser.add_argument("--target-last-n", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="data/processed/exp3")
    args = parser.parse_args()
    args.splits = parse_splits(args.splits)

    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    llada_model, llada_tokenizer = load_llada(args.llada_model, args.device, args.dtype)
    ar_model = ar_tokenizer = target_tokenizer = None
    if not args.skip_ar:
        ar_model, ar_tokenizer = load_ar_teacher(args.ar_model, args.device, args.dtype)
        target_tokenizer = AutoTokenizer.from_pretrained(args.llada_model, trust_remote_code=True)

    for dataset_name in datasets:
        df = compute_dataset_metrics(args, dataset_name, llada_model, llada_tokenizer, ar_model, ar_tokenizer, target_tokenizer)
        output = output_dir / f"importance_metrics_{dataset_name}.csv"
        df.to_csv(output, index=False)
        print(f"Wrote {len(df)} rows to {output}")


if __name__ == "__main__":
    main()
