from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/unmasking_order_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/unmasking_order_cache")

import matplotlib.pyplot as plt
import pandas as pd


def load_frames(input_dir: Path, datasets: list[str]) -> dict[str, pd.DataFrame]:
    frames = {}
    for dataset in datasets:
        path = input_dir / f"importance_metrics_{dataset}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frames[dataset] = pd.read_csv(path)
    return frames


def plot_cross_task_metric(frames: dict[str, pd.DataFrame], metric: str, output_dir: Path) -> None:
    available = {name: df for name, df in frames.items() if metric in df.columns and "role" in df.columns}
    if not available:
        print(f"Skipping {metric}: no input frame has both role and metric.")
        return
    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4), squeeze=False)
    for ax, (dataset, df) in zip(axes[0], available.items()):
        plot_df = df[["role", metric]].dropna()
        if plot_df.empty:
            ax.set_title(dataset)
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue
        plot_df.boxplot(column=metric, by="role", ax=ax, rot=25)
        ax.set_title(dataset)
        ax.set_xlabel("")
    fig.suptitle(f"{metric} by role across tasks")
    fig.tight_layout()
    fig.savefig(output_dir / f"exp3_{metric}_cross_task.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_role_rankings(frames: dict[str, pd.DataFrame], output_dir: Path) -> None:
    lines = []
    records = []
    for dataset, df in frames.items():
        if {"role", "causal_importance"}.issubset(df.columns):
            ranking = df.groupby("role")["causal_importance"].mean().sort_values(ascending=False)
            lines.append(f"\n=== {dataset} ===")
            lines.append(str(ranking))
            for role, value in ranking.items():
                records.append({"dataset": dataset, "role": role, "mean_causal_importance": value})
    text = "\n".join(lines) if lines else "No causal_importance role rankings available."
    (output_dir / "exp3_role_causal_rankings.txt").write_text(text)
    if records:
        pd.DataFrame(records).to_csv(output_dir / "exp3_role_causal_rankings.csv", index=False)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze cross-task differences in token-importance patterns.")
    parser.add_argument("--input-dir", default="data/processed/exp3")
    parser.add_argument("--datasets", default="gsm8k,math500,mbpp")
    parser.add_argument("--output-dir", default="results/exp3_cross_task")
    args = parser.parse_args()

    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = load_frames(Path(args.input_dir), datasets)
    for metric in ["entropy", "ar_difficulty", "causal_importance"]:
        plot_cross_task_metric(frames, metric, output_dir)
    write_role_rankings(frames, output_dir)


if __name__ == "__main__":
    main()
