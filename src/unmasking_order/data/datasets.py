from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import load_dataset

from unmasking_order.evaluation.answers import GSM8K_ANSWER_RE, extract_gsm8k_answer, extract_math_answer


@dataclass
class ExperimentSample:
    sample_id: str
    dataset: str
    prompt_text: str
    response_text: str
    answer_text: str | None
    raw: dict[str, Any]


def format_gsm8k_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:"


def format_math_prompt(problem: str) -> str:
    return f"Problem: {problem.strip()}\nSolution:"


def format_mbpp_prompt(record: dict[str, Any]) -> str:
    task = record.get("text") or record.get("prompt") or record.get("task") or ""
    tests = record.get("test_list") or record.get("test") or []
    tests_text = "\n".join(tests) if isinstance(tests, list) else str(tests)
    return f"{task.strip()}\n\nTests:\n{tests_text}\n\nCode:\n"


def sample_from_record(dataset: str, record: dict[str, Any], idx: int) -> ExperimentSample:
    if dataset == "gsm8k":
        answer = str(record["answer"])
        raw_final = GSM8K_ANSWER_RE.search(answer)
        return ExperimentSample(
            sample_id=f"gsm8k-{idx}",
            dataset="gsm8k",
            prompt_text=format_gsm8k_prompt(record["question"]),
            response_text=" " + answer,
            answer_text=raw_final.group(1) if raw_final else extract_gsm8k_answer(answer),
            raw=dict(record),
        )

    if dataset in {"math500", "math"}:
        problem = record.get("problem") or record.get("question") or ""
        solution = record.get("solution") or record.get("answer") or ""
        final_answer = record.get("answer") if "answer" in record else None
        return ExperimentSample(
            sample_id=f"math500-{idx}",
            dataset="math500",
            prompt_text=format_math_prompt(problem),
            response_text=" " + str(solution),
            answer_text=extract_math_answer(str(solution), final_answer),
            raw=dict(record),
        )

    if dataset == "mbpp":
        code = record.get("code") or record.get("canonical_solution") or ""
        # For code, use the final non-empty line as a lightweight proxy target.
        non_empty = [line.strip() for line in str(code).splitlines() if line.strip()]
        answer_text = non_empty[-1] if non_empty else None
        return ExperimentSample(
            sample_id=f"mbpp-{idx}",
            dataset="mbpp",
            prompt_text=format_mbpp_prompt(record),
            response_text=str(code),
            answer_text=answer_text,
            raw=dict(record),
        )

    raise ValueError(f"Unsupported dataset: {dataset}")


def load_experiment_dataset(
    dataset: str,
    split: str,
    limit: int | None = None,
    dataset_id: str | None = None,
    dataset_config: str | None = None,
) -> list[ExperimentSample]:
    if dataset == "gsm8k":
        hf_id = dataset_id or "openai/gsm8k"
        config = dataset_config or "main"
        ds = load_dataset(hf_id, config, split=split)
    elif dataset in {"math500", "math"}:
        hf_id = dataset_id or "HuggingFaceH4/MATH-500"
        if dataset_config:
            ds = load_dataset(hf_id, dataset_config, split=split)
        else:
            ds = load_dataset(hf_id, split=split)
    elif dataset == "mbpp":
        hf_id = dataset_id or "google-research-datasets/mbpp"
        if dataset_config:
            ds = load_dataset(hf_id, dataset_config, split=split)
        else:
            ds = load_dataset(hf_id, split=split)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [sample_from_record(dataset, dict(record), idx) for idx, record in enumerate(ds)]
