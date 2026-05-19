from __future__ import annotations

import argparse
from typing import Sequence

import torch

from unmasking_order.models.llada import MASK_ID, choose_token, encode, load_llada, model_logits


@torch.no_grad()
def generate_with_oracle_ordering(
    model,
    prompt_ids: Sequence[int],
    gen_length: int,
    ordering: Sequence[int],
    device: str,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> list[int]:
    if len(ordering) != gen_length:
        raise ValueError(f"ordering length {len(ordering)} != gen_length {gen_length}")
    prompt_ids = list(prompt_ids)
    prompt_len = len(prompt_ids)
    x = torch.tensor([prompt_ids + [MASK_ID] * gen_length], device=device)

    for pos in ordering:
        abs_pos = prompt_len + int(pos)
        logits = model_logits(model, x)[0, abs_pos]
        token_id = choose_token(logits, greedy=greedy, temperature=temperature, top_p=top_p)
        x[0, abs_pos] = token_id
    return x[0, prompt_len:].detach().cpu().tolist()


@torch.no_grad()
def generate_dynamic_confidence(
    model,
    prompt_ids: Sequence[int],
    gen_length: int,
    device: str,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> list[int]:
    """Default dLLM-style 1-token-per-step confidence schedule."""
    prompt_ids = list(prompt_ids)
    prompt_len = len(prompt_ids)
    x = torch.tensor([prompt_ids + [MASK_ID] * gen_length], device=device)

    for _ in range(gen_length):
        logits = model_logits(model, x)[0]
        mask_positions = torch.where(x[0, prompt_len:] == MASK_ID)[0]
        if mask_positions.numel() == 0:
            break
        masked_abs = prompt_len + mask_positions
        probs = torch.softmax(logits[masked_abs].float(), dim=-1)
        confidence = probs.max(dim=-1).values
        chosen_rel = int(mask_positions[int(confidence.argmax().item())].item())
        abs_pos = prompt_len + chosen_rel
        token_id = choose_token(logits[abs_pos], greedy=greedy, temperature=temperature, top_p=top_p)
        x[0, abs_pos] = token_id
    return x[0, prompt_len:].detach().cpu().tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug ordered generation on a single prompt.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--gen-length", type=int, required=True)
    parser.add_argument("--ordering", default="ar", help="'ar', 'reverse', or comma-separated response positions.")
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    model, tokenizer = load_llada(args.model, args.device, args.dtype)
    prompt_ids = encode(tokenizer, args.prompt)
    if args.ordering == "ar":
        ordering = list(range(args.gen_length))
    elif args.ordering == "reverse":
        ordering = list(reversed(range(args.gen_length)))
    else:
        ordering = [int(part) for part in args.ordering.split(",") if part.strip()]
    output_ids = generate_with_oracle_ordering(
        model,
        prompt_ids,
        args.gen_length,
        ordering,
        args.device,
        greedy=not args.sample,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(tokenizer.decode(output_ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
