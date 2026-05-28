"""
visualization.py — Generate and save all plots.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import OUT_FIGURES, OUT_LOGS, OUT_REPORTS, EMOTION_LABELS, EMOTION_NAMES

sns.set_theme(style="darkgrid", palette="muted")
os.makedirs(OUT_FIGURES, exist_ok=True)


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def plot_training_curves(model_name: str, history: dict, save: bool = True):
    """Plot train/val loss + accuracy curves for one model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train", linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val",   linewidth=2, linestyle="--")
    axes[0].set_title(f"{model_name} — Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train", linewidth=2)
    axes[1].plot(epochs, history["val_acc"],   label="Val",   linewidth=2, linestyle="--")
    axes[1].set_title(f"{model_name} — Accuracy")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.suptitle(f"Training History — {model_name}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if save:
        path = os.path.join(OUT_FIGURES, f"{model_name.lower().replace('+','_').replace(' ','_')}_curves.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved {path}")
    return fig


def plot_confusion_matrix(cm: list, class_names: list, model_name: str, save: bool = True):
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_arr, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout()
    if save:
        path = os.path.join(OUT_FIGURES, f"{model_name.lower().replace('+','_').replace(' ','_')}_cm.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved {path}")
    return fig


def plot_model_comparison(results: dict, save: bool = True):
    """Bar chart comparing Accuracy / Precision / Recall / F1 across models."""
    models  = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for i, (model, color) in enumerate(zip(models, colors)):
        vals = [results[model].get(m, 0) for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=model, color=color, alpha=0.88)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Comparison — Evaluation Metrics", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    fig.tight_layout()
    if save:
        path = os.path.join(OUT_FIGURES, "model_comparison.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved {path}")
    return fig


def generate_all_figures():
    """Generate all figures from saved logs."""
    # Training curves
    for name, fname in [
        ("DNN+TF-IDF", "dnn_history.json"),
        ("XLM-R",      "xlmr_history.json"),
        ("Fusion",     "fusion_history.json"),
    ]:
        path = os.path.join(OUT_LOGS, fname)
        if os.path.exists(path):
            plot_training_curves(name, _load_json(path))
        else:
            print(f"[Viz] Skipping {name} curves — log not found.")

    # Comparison chart
    comp_path = os.path.join(OUT_REPORTS, "comparison.json")
    if os.path.exists(comp_path):
        results = _load_json(comp_path)
        plot_model_comparison(results)
        # Confusion matrices
        class_names = [EMOTION_NAMES.get(l, l) for l in sorted(EMOTION_LABELS)]
        for name, r in results.items():
            if "confusion_matrix" in r:
                plot_confusion_matrix(r["confusion_matrix"], class_names, name)
    else:
        print("[Viz] No comparison.json found.")


if __name__ == "__main__":
    generate_all_figures()
