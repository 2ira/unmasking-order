# dLLM Unmasking Order Pre-Experiments

This repository studies whether token-importance metrics expose different reasoning signals, and whether different tasks prefer different dLLM unmasking orders.

The codebase now follows a layered `src/` layout: reusable domain code lives under `src/unmasking_order/`, while runnable experiment entry points live under `src/unmasking_order/experiments/`.

## Repository Layout

```text
.
├── configs/                         # Future YAML configs for larger runs
├── data/
│   ├── raw/                         # Downloaded or original datasets
│   ├── interim/                     # Temporary run artifacts
│   ├── processed/                   # Cached metric CSVs
│   └── external/                    # External assets or metadata
├── results/                         # Figures, summaries, prediction JSONL
├── scripts/                         # Lightweight local utilities
├── src/unmasking_order/
│   ├── data/                        # HF dataset loading and sample formatting
│   ├── models/                      # LLaDA/Qwen loading and forward helpers
│   ├── metrics/                     # Token role and metric helpers
│   ├── generation/                  # dLLM generation and oracle unmasking
│   ├── evaluation/                  # Answer extraction and exact match
│   ├── analysis/                    # Plotting/analysis namespace
│   ├── training/                    # Reserved for future training code
│   ├── utils/                       # Truly generic helpers
│   └── experiments/
│       ├── exp1/                    # Token-importance correlation
│       ├── exp2/                    # Oracle ordering evaluation
│       └── exp3/                    # Cross-task pattern analysis
├── pyproject.toml
├── requirements.txt
└── setup.sh
```

## Setup

On the target GPU machine:

```bash
bash setup.sh
```

The script creates a `dllm_exp` conda environment when conda is available, installs PyTorch CUDA 12.4 wheels, clones `ZHZisZZ/dllm`, installs the lm-eval submodule, installs this repo, and warms HF cache metadata for:

- `GSAI-ML/LLaDA-8B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`

If your cluster already has an environment:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

After `pip install -e .`, console commands such as `uo-exp1-entropy` and `uo-exp2-gsm8k` are available.

## Smoke Check

This does not load large models:

```bash
PYTHONPATH=src python scripts/smoke_test.py
PYTHONPATH=src python -m compileall src scripts
```

If the package is installed with `pip install -e .`, `PYTHONPATH=src` is not needed.

## Exp1: Token Importance Correlation

Recommended first pass: compute 200 GSM8K samples with 50 causal ablations per sample.

```bash
python -m unmasking_order.experiments.exp1.compute_entropy \
  --dataset gsm8k --split 'train[:200]' \
  --output data/processed/exp1/entropy_gsm8k.csv

python -m unmasking_order.experiments.exp1.compute_ar_difficulty \
  --dataset gsm8k --split 'train[:200]' \
  --output data/processed/exp1/ar_difficulty_gsm8k.csv

python -m unmasking_order.experiments.exp1.classify_roles \
  --dataset gsm8k --split 'train[:200]' \
  --output data/processed/exp1/roles_gsm8k.csv

python -m unmasking_order.experiments.exp1.compute_causal_importance \
  --dataset gsm8k --split 'train[:200]' \
  --batch-size 8 --max-positions 50 \
  --output data/processed/exp1/causal_importance_gsm8k.csv

python -m unmasking_order.experiments.exp1.merge_and_analyze \
  --output-dir results/exp1_gsm8k
```

Equivalent installed commands:

```bash
uo-exp1-entropy
uo-exp1-ar-difficulty
uo-exp1-roles
uo-exp1-causal
uo-exp1-analyze
```

Outputs include:

- `results/exp1_gsm8k/importance_metrics_merged.csv`
- `results/exp1_gsm8k/exp1_spearman_correlation.csv`
- `results/exp1_gsm8k/exp1_correlation_matrix.png`
- role-conditioned boxplots
- `results/exp1_gsm8k/exp1_diagnostics.txt`

## Exp2: Oracle Ordering Upper Bound

Run a short GSM8K oracle evaluation:

```bash
python -m unmasking_order.experiments.exp2.run_gsm8k_evaluation \
  --split test --limit 200 \
  --strategies confidence_dynamic,ar,low_entropy_first,logic_role,low_causal_first,high_causal_first \
  --causal-batch-size 8 \
  --max-causal-positions 0 \
  --output-dir results/exp2/gsm8k_200
```

Important details:

- Generation uses ground-truth response length and oracle position order only.
- It does not fill ground-truth tokens; each unmasked position is predicted by LLaDA.
- `--max-causal-positions 0` computes all non-answer positions for causal ordering. Use `50` for a cheaper trend check.
- `confidence_dynamic` is the 1-token-per-step dLLM-style baseline. `confidence_static` is the fully masked one-shot confidence order.

Outputs:

- `predictions.jsonl`
- `summary.csv`

## Exp3: Cross-Task Ordering Pattern Differences

For a quick cross-task proxy run:

```bash
python -m unmasking_order.experiments.exp3.run_all_datasets \
  --datasets gsm8k,math500,mbpp \
  --skip-ar \
  --max-causal-positions 50 \
  --output-dir data/processed/exp3

python -m unmasking_order.experiments.exp3.cross_task_analysis \
  --input-dir data/processed/exp3 \
  --output-dir results/exp3_cross_task
```

Defaults:

- GSM8K: `openai/gsm8k`, split `train[:200]`
- MATH-500: `HuggingFaceH4/MATH-500`, split `test[:200]`
- MBPP: `google-research-datasets/mbpp`, split `test[:200]`

For MBPP, causal importance is a lightweight token-target proxy over code text, not test-pass-rate ablation. Treat it as a pattern diagnostic, not final evidence.

## Practical Run Order

1. Run the smoke check.
2. Run Exp1 on GSM8K 50 samples with `--max-positions 20`.
3. Scale Exp1 to 200 samples with `--max-positions 50`.
4. Inspect Spearman correlation and diagnostics.
5. If causal importance is sufficiently distinct, run Exp2 on GSM8K 200.
6. Run Exp3 after Exp1 scripts are stable.
