# Architecture

The repository separates reusable research code from experiment orchestration.

## Layers

- `unmasking_order.data`: dataset loading, prompt/response formatting, sample normalization.
- `unmasking_order.models`: model and tokenizer loading, LLaDA/Qwen forward helpers, masking constants.
- `unmasking_order.metrics`: token-level feature or importance utilities.
- `unmasking_order.generation`: decoding algorithms and oracle unmasking routines.
- `unmasking_order.evaluation`: answer extraction, normalization, and scoring.
- `unmasking_order.analysis`: plotting and summary helpers.
- `unmasking_order.training`: reserved for future trainable policies or heads.
- `unmasking_order.experiments`: command-line scripts that wire the layers together.

## Dependency Direction

Experiment modules may depend on all lower layers. Lower layers should not import experiment modules unless the function is being promoted into a reusable package layer.

Suggested direction:

```text
experiments -> analysis -> evaluation -> generation -> metrics -> models -> data
```

In practice, metrics and generation both use model helpers, while evaluation is deliberately lightweight and model-free.

## Adding a New Task

1. Add dataset formatting in `unmasking_order.data.datasets`.
2. Add answer extraction in `unmasking_order.evaluation.answers` if needed.
3. Reuse Exp1 metric scripts with `--dataset`.
4. Add task-specific evaluation under `unmasking_order.experiments.exp2` or a new experiment namespace.

## Adding a New Ordering Strategy

1. Implement reusable ordering logic in `unmasking_order.generation` or `unmasking_order.metrics`.
2. Register it in `unmasking_order.experiments.exp2.compute_orderings`.
3. Add it to the strategy list in the evaluation script.
4. Document its assumptions in the README.
