from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/unmasking_order_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/unmasking_order_cache")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from unmasking_order.analysis import merge_metric_frames


def read_metric_csv(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    return pd.read_csv(csv_path)


def merge_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Backward-compatible alias for existing scripts/tests."""
    return merge_metric_frames(frames)


def save_correlation(df: pd.DataFrame, output_dir: Path) -> None:
    numeric_cols = [col for col in ["entropy", "ar_difficulty", "causal_importance"] if col in df.columns]
    if len(numeric_cols) < 2:
        print("Skipping correlation heatmap: need at least two numeric metric columns.")
        return
    corr = df[numeric_cols].corr(method="spearman", min_periods=20)
    corr.to_csv(output_dir / "exp1_spearman_correlation.csv")
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="RdBu_r", vmin=-1, vmax=1, square=True)
    plt.title("Spearman Correlation between Token Importance Metrics")
    plt.tight_layout()
    plt.savefig(output_dir / "exp1_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_role_plots(df: pd.DataFrame, output_dir: Path) -> None:
    if "role" not in df.columns:
        print("Skipping role plots: no role column.")
        return
    for metric in ["entropy", "ar_difficulty", "causal_importance"]:
        if metric not in df.columns:
            continue
        plot_df = df[["role", metric]].dropna()
        if plot_df.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        plot_df.boxplot(column=metric, by="role", ax=ax, rot=25)
        ax.set_title(f"{metric} distribution by logical role")
        fig.suptitle("")
        fig.tight_layout()
        fig.savefig(output_dir / f"exp1_{metric}_by_role.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def print_diagnostics(df: pd.DataFrame, output_dir: Path) -> None:
    lines = []
    if {"entropy", "causal_importance", "token_text"}.issubset(df.columns):
        valid = df.dropna(subset=["entropy", "causal_importance"])
        if not valid.empty:
            high_ent_low_causal = valid[
                (valid["entropy"] > valid["entropy"].quantile(0.8))
                & (valid["causal_importance"] < valid["causal_importance"].quantile(0.2))
            ]
            high_causal_low_ent = valid[
                (valid["causal_importance"] > valid["causal_importance"].quantile(0.8))
                & (valid["entropy"] < valid["entropy"].quantile(0.2))
            ]
            lines.append("High-entropy but low-causal tokens:")
            lines.append(str(high_ent_low_causal["token_text"].value_counts().head(20)))
            lines.append("\nHigh-causal but low-entropy tokens:")
            lines.append(str(high_causal_low_ent["token_text"].value_counts().head(20)))
    if "role" in df.columns and "causal_importance" in df.columns:
        lines.append("\nMean causal importance by role:")
        lines.append(str(df.groupby("role")["causal_importance"].mean().sort_values(ascending=False)))
    text = "\n".join(lines) if lines else "No diagnostics available."
    (output_dir / "exp1_diagnostics.txt").write_text(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Exp1 metric CSVs and generate correlation/role diagnostics.")
    parser.add_argument("--entropy", default="data/processed/exp1/entropy_gsm8k.csv")
    parser.add_argument("--ar", default="data/processed/exp1/ar_difficulty_gsm8k.csv")
    parser.add_argument("--roles", default="data/processed/exp1/roles_gsm8k.csv")
    parser.add_argument("--causal", default="data/processed/exp1/causal_importance_gsm8k.csv")
    parser.add_argument("--output-dir", default="results/exp1_gsm8k")
    parser.add_argument("--merged-output", default=None)
    args = parser.parse_args()

    frames = [frame for frame in [read_metric_csv(args.entropy), read_metric_csv(args.ar), read_metric_csv(args.roles), read_metric_csv(args.causal)] if frame is not None]
    if not frames:
        raise SystemExit("No input CSVs provided.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = merge_frames(frames)
    merged_output = Path(args.merged_output) if args.merged_output else output_dir / "importance_metrics_merged.csv"
    df.to_csv(merged_output, index=False)
    print(f"Wrote merged metrics to {merged_output}")

    save_correlation(df, output_dir)
    save_role_plots(df, output_dir)
    print_diagnostics(df, output_dir)


if __name__ == "__main__":
    main()
