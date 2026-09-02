"""Compare the three trained 3D classifiers side by side.

Reads the ``*_result.json`` files written by the training scripts and prints a
comparison table. With ``--plot`` it also writes, into the results folder:

    * comparison.png          overall test vs. best-val accuracy
    * per_class_accuracy.png  grouped per-class test accuracy
    * confusion_matrices.png  one confusion matrix per model (counts + recall)
    * training_curves.png     val accuracy and train/val loss over epochs
    * summary.csv / summary.md  machine- and human-readable tables

Usage:
    python scripts/compare.py
    python scripts/compare.py --plot
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np

from _common import CLASS_NAMES, DEFAULT_RESULTS_ROOT

MODELS = [
    ("voxels", "3D CNN (voxels)"),
    ("mesh", "Mesh GCN (PyTorch3D)"),
    ("pointnet", "PointNet (point cloud)"),
]

COLORS = ["#4C72B0", "#55A868", "#C44E52"]


def load_results(results_root: str) -> List[Dict]:
    results = []
    for key, title in MODELS:
        path = os.path.join(results_root, key, "result.json")
        if not os.path.isfile(path):
            print(f"! missing result: {path} (train this model first)")
            continue
        with open(path) as f:
            blob = json.load(f)
        blob["_title"] = title
        results.append(blob)
    return results


def print_table(results: List[Dict]) -> None:
    if not results:
        print("No results found. Train the models first.")
        return

    line = "=" * 78
    print(line)
    print("3D SHAPE CLASSIFIER COMPARISON")
    print(line)

    header = f"{'Model':<26}{'Test Acc':>10}{'Val Acc':>10}{'Params':>12}{'Time(s)':>10}"
    print(header)
    print("-" * 78)
    for r in results:
        print(
            f"{r['_title']:<26}"
            f"{r['test_accuracy']*100:>9.2f}%"
            f"{r['best_val_accuracy']*100:>9.2f}%"
            f"{r['num_parameters']:>12,}"
            f"{r['train_seconds']:>10.1f}"
        )

    print()
    print("Per-class test accuracy (%)")
    print("-" * 78)
    name_w = 26
    print(f"{'Model':<{name_w}}" + "".join(f"{c[:9]:>10}" for c in CLASS_NAMES))
    for r in results:
        row = f"{r['_title']:<{name_w}}"
        for c in CLASS_NAMES:
            row += f"{r['per_class_accuracy'].get(c, 0.0)*100:>10.1f}"
        print(row)

    print()
    best = max(results, key=lambda r: r["test_accuracy"])
    print(f"Best overall: {best['_title']} @ {best['test_accuracy']*100:.2f}% test accuracy")
    print(line)


def write_summary_tables(results: List[Dict], results_root: str) -> None:
    """Write machine-readable (CSV) and Markdown summary tables."""
    csv_path = os.path.join(results_root, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["model", "modality", "test_accuracy", "best_val_accuracy",
             "num_parameters", "train_seconds"]
            + [f"acc_{c}" for c in CLASS_NAMES]
        )
        for r in results:
            writer.writerow(
                [r["_title"], r.get("modality", ""),
                 f"{r['test_accuracy']:.4f}", f"{r['best_val_accuracy']:.4f}",
                 r["num_parameters"], f"{r['train_seconds']:.1f}"]
                + [f"{r['per_class_accuracy'].get(c, 0.0):.4f}" for c in CLASS_NAMES]
            )

    md_path = os.path.join(results_root, "summary.md")
    with open(md_path, "w") as f:
        f.write("# 3D Shape Classifier Comparison\n\n")
        f.write("| Model | Test Acc | Val Acc | Params | Train time (s) |\n")
        f.write("|-------|---------:|--------:|-------:|---------------:|\n")
        for r in results:
            f.write(
                f"| {r['_title']} | {r['test_accuracy']*100:.2f}% | "
                f"{r['best_val_accuracy']*100:.2f}% | {r['num_parameters']:,} | "
                f"{r['train_seconds']:.1f} |\n"
            )
        f.write("\n## Per-class test accuracy (%)\n\n")
        f.write("| Model | " + " | ".join(CLASS_NAMES) + " |\n")
        f.write("|-------|" + "|".join(["---:"] * len(CLASS_NAMES)) + "|\n")
        for r in results:
            cells = " | ".join(
                f"{r['per_class_accuracy'].get(c, 0.0)*100:.1f}" for c in CLASS_NAMES
            )
            f.write(f"| {r['_title']} | {cells} |\n")
    print(f"Saved tables -> {csv_path}, {md_path}")


def _plot_overall(results, plt, results_root):
    """Grouped bar chart: test vs. best-val accuracy per model."""
    titles = [r["_title"] for r in results]
    test_acc = [r["test_accuracy"] * 100 for r in results]
    val_acc = [r["best_val_accuracy"] * 100 for r in results]

    x = np.arange(len(titles))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width / 2, test_acc, width, label="Test", color="#4C72B0")
    b2 = ax.bar(x + width / 2, val_acc, width, label="Best val", color="#DD8452")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Overall accuracy by classifier")
    ax.set_xticks(x)
    ax.set_xticklabels(titles)
    ax.set_ylim(0, 100)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{bar.get_height():.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    out = os.path.join(results_root, "comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out}")


def _plot_per_class(results, plt, results_root):
    """Grouped bar chart of per-class test accuracy across models."""
    x = np.arange(len(CLASS_NAMES))
    n = len(results)
    width = 0.8 / max(n, 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, r in enumerate(results):
        vals = [r["per_class_accuracy"].get(c, 0.0) * 100 for c in CLASS_NAMES]
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width,
               label=r["_title"], color=COLORS[i % len(COLORS)])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Per-class test accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(results_root, "per_class_accuracy.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out}")


def _plot_confusion(results, plt, results_root):
    """Row-normalized confusion matrices (recall) with raw counts annotated."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)
    for ax, r in zip(axes[0], results):
        cm = np.array(r.get("confusion_matrix", []), dtype=float)
        if cm.size == 0:
            ax.axis("off")
            continue
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(r["_title"], fontsize=10)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(CLASS_NAMES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Confusion matrices (counts; shaded by per-class recall)")
    fig.tight_layout()
    out = os.path.join(results_root, "confusion_matrices.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out}")


def _plot_training_curves(results, plt, results_root):
    """Validation accuracy and train/val loss over epochs."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, r in enumerate(results):
        hist = r.get("history", {})
        color = COLORS[i % len(COLORS)]
        epochs = range(1, len(hist.get("val_acc", [])) + 1)
        if hist.get("val_acc"):
            ax_acc.plot(epochs, [a * 100 for a in hist["val_acc"]],
                        label=r["_title"], color=color)
        if hist.get("train_loss"):
            ax_loss.plot(epochs, hist["train_loss"], color=color, linestyle="-",
                         label=f"{r['_title']} (train)")
        if hist.get("val_loss"):
            ax_loss.plot(epochs, hist["val_loss"], color=color, linestyle="--",
                         label=f"{r['_title']} (val)")
    ax_acc.set_title("Validation accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend(fontsize=8)
    ax_acc.grid(alpha=0.3)
    ax_loss.set_title("Training / validation loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(fontsize=7)
    ax_loss.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(results_root, "training_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out}")


def make_plots(results: List[Dict], results_root: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots.")
        return

    _plot_overall(results, plt, results_root)
    _plot_per_class(results, plt, results_root)
    _plot_confusion(results, plt, results_root)
    _plot_training_curves(results, plt, results_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the three classifiers")
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    results = load_results(args.results_root)
    print_table(results)
    if results:
        write_summary_tables(results, args.results_root)
    if args.plot:
        make_plots(results, args.results_root)


if __name__ == "__main__":
    main()
