from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from unmasking_order.data import load_experiment_dataset
from unmasking_order.models.llada import decode_token, encode, load_ar_teacher


def token_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(encoded["input_ids"]), [tuple(span) for span in encoded["offset_mapping"]]
    except (NotImplementedError, TypeError, ValueError):
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        spans = []
        cursor = 0
        for token_id in token_ids:
            piece = tokenizer.decode([token_id], skip_special_tokens=False)
            if piece:
                found = text.find(piece, cursor)
                start = found if found >= 0 else cursor
                end = min(len(text), start + len(piece))
            else:
                start = end = cursor
            spans.append((start, end))
            cursor = end
        return list(token_ids), spans


def overlap_average(target_spans: list[tuple[int, int]], source_spans: list[tuple[int, int]], source_values: np.ndarray) -> np.ndarray:
    mapped = []
    for start, end in target_spans:
        weights = []
        values = []
        for (src_start, src_end), value in zip(source_spans, source_values):
            overlap = max(0, min(end, src_end) - max(start, src_start))
            if overlap > 0:
                weights.append(overlap)
                values.append(value)
        if weights:
            mapped.append(float(np.average(values, weights=weights)))
        else:
            mapped.append(float("nan"))
    return np.asarray(mapped, dtype=np.float32)


def compute_ar_loss_on_response(ar_model, ar_tokenizer, prompt_text: str, response_text: str, device: str) -> tuple[list[int], list[tuple[int, int]], np.ndarray]:
    full_text = prompt_text + response_text
    prompt_ids, _ = token_offsets(ar_tokenizer, prompt_text)
    full_ids, full_offsets = token_offsets(ar_tokenizer, full_text)
    input_ids = torch.tensor([full_ids], device=device)
    with torch.no_grad():
        logits = ar_model(input_ids).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    losses = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1)).view(shift_labels.shape)[0]

    response_token_start = max(len(prompt_ids) - 1, 0)
    resp_losses = losses[response_token_start:].detach().float().cpu().numpy()
    resp_ids = full_ids[len(prompt_ids) :]
    # Loss predicting token k is stored at k-1. Align spans to response token ids.
    resp_offsets = full_offsets[len(prompt_ids) :]
    if len(resp_losses) > len(resp_ids):
        resp_losses = resp_losses[: len(resp_ids)]
    return resp_ids, resp_offsets, resp_losses


def compute_ar_difficulty_for_sample(ar_model, ar_tokenizer, target_tokenizer, prompt_text: str, response_text: str, device: str) -> list[dict]:
    target_ids, target_spans = token_offsets(target_tokenizer, response_text)
    _, ar_spans, ar_losses = compute_ar_loss_on_response(ar_model, ar_tokenizer, prompt_text, response_text, device)
    mapped_losses = overlap_average(target_spans, ar_spans, ar_losses)
    rows = []
    for pos, (token_id, value) in enumerate(zip(target_ids, mapped_losses)):
        rows.append(
            {
                "token_pos": pos,
                "token_id": int(token_id),
                "token_text": decode_token(target_tokenizer, token_id),
                "ar_difficulty": float(value),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute AR teacher-forcing NLL aligned to LLaDA token positions.")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500", "math", "mbpp"])
    parser.add_argument("--split", default="train[:500]")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--ar-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--target-tokenizer", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--output", default="data/processed/exp1/ar_difficulty_gsm8k.csv")
    args = parser.parse_args()

    samples = load_experiment_dataset(args.dataset, args.split, args.limit, args.dataset_id, args.dataset_config)
    ar_model, ar_tokenizer = load_ar_teacher(args.ar_model, args.device, args.dtype)
    target_tokenizer = AutoTokenizer.from_pretrained(args.target_tokenizer, trust_remote_code=True)
    all_rows = []
    for sample in tqdm(samples, desc="ar_difficulty"):
        rows = compute_ar_difficulty_for_sample(ar_model, ar_tokenizer, target_tokenizer, sample.prompt_text, sample.response_text, args.device)
        for row in rows:
            row.update({"sample_id": sample.sample_id, "dataset": sample.dataset})
        all_rows.extend(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output, index=False)
    print(f"Wrote {len(all_rows)} rows to {output}")


if __name__ == "__main__":
    main()
