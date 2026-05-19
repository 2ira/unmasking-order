from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

MASK_ID = 126336


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    dtype: torch.dtype
    device: str


def resolve_dtype(dtype: str) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    return mapping[dtype.lower()]


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_llada(
    model_name: str = "GSAI-ML/LLaDA-8B-Instruct",
    device: str | None = None,
    dtype: str = "bf16",
):
    device = device or default_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=resolve_dtype(dtype))
    model.to(device)
    model.eval()
    return model, tokenizer


def load_ar_teacher(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    device: str | None = None,
    dtype: str = "bf16",
):
    device = device or default_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=bool("Qwen" not in model_name), torch_dtype=resolve_dtype(dtype))
    model.to(device)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def encode(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def decode_token(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode([int(token_id)], skip_special_tokens=False)


def model_logits(model: torch.nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    if attention_mask is None:
        outputs = model(input_ids)
    else:
        outputs = model(input_ids, attention_mask=attention_mask)
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, tuple):
        return outputs[0]
    raise TypeError(f"Unsupported model output type: {type(outputs)!r}")


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)


def confidence_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.float(), dim=-1).max(dim=-1).values


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def answer_logprob_from_logits(
    logits: torch.Tensor,
    input_ids: Sequence[int],
    prompt_len: int,
    answer_positions: Sequence[int],
) -> torch.Tensor:
    """Average answer-token log prob for each batch row."""
    if len(answer_positions) == 0:
        raise ValueError("answer_positions must not be empty")
    values = []
    for pos in answer_positions:
        abs_pos = prompt_len + pos
        target_id = int(input_ids[pos])
        values.append(torch.log_softmax(logits[:, abs_pos, :].float(), dim=-1)[:, target_id])
    return torch.stack(values, dim=0).mean(dim=0)


def clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sample_positions(resp_len: int, excluded: set[int], max_positions: int | None, seed: int = 0) -> list[int]:
    candidates = [idx for idx in range(resp_len) if idx not in excluded]
    if max_positions is None or max_positions <= 0 or max_positions >= len(candidates):
        return candidates
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(candidates, size=max_positions, replace=False).tolist())
    return chosen


def pad_2d(sequences: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
    for row, seq in enumerate(sequences):
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, : len(seq)] = 1
    return input_ids, attention_mask


def top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return probs
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative > top_p
    mask[..., 1:] = mask[..., :-1].clone()
    mask[..., 0] = False
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    filtered = torch.zeros_like(probs)
    filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_probs)
    denom = filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return filtered / denom


def choose_token(logits: torch.Tensor, greedy: bool = True, temperature: float = 1.0, top_p: float = 1.0) -> int:
    if greedy:
        return int(logits.float().argmax().item())
    probs = torch.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
    probs = top_p_filter(probs, top_p)
    return int(torch.multinomial(probs, num_samples=1).item())
