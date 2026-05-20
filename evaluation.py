"""
evaluation.py
=============
Computes classification metrics and generates evaluation charts:
  - Metrics table (Accuracy, Precision, Recall, F1, ROC-AUC)
  - Confusion matrices (one per model)
  - ROC curves (all models on one chart)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
)
from models import MODEL_COLORS


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
def evaluate_all(trained: dict, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute all classification metrics for every model."""
    metrics = {}
    for name, info in trained.items():
        model  = info["model"]
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics[name] = {
            "Accuracy":  round(accuracy_score(y_test, y_pred),  4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, y_pred,    zero_division=0), 4),
            "F1":        round(f1_score(y_test, y_pred,        zero_division=0), 4),
            "ROC-AUC":   round(roc_auc_score(y_test, y_prob),  4),
            "y_pred":    y_pred,
            "y_prob":    y_prob,
        }
    return metrics


def make_metrics_html(metrics: dict) -> str:
    """Render metrics as a styled HTML table with best-in-class badges."""
    metric_keys = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    best = {m: max(metrics, key=lambda k: metrics[k][m]) for m in metric_keys}

    rows = ""
    for model, m in metrics.items():
        color = MODEL_COLORS[model]
        cells = ""
        for mk in metric_keys:
            badge = " 🏆" if best[mk] == model else ""
            cells += f"<td style='padding:6px 12px;text-align:center'>{m[mk]:.4f}{badge}</td>"
        rows += (
            f"<tr>"
            f"<td style='padding:6px 14px;font-weight:600;color:{color}'>{model}</td>"
            f"{cells}</tr>"
        )

    headers = "".join(f"<th style='padding:8px 12px'>{m}</th>" for m in metric_keys)
    return (
        "<table style='border-collapse:collapse;width:100%;font-size:14px'>"
        f"<thead><tr style='background:#f0f0f0'>"
        f"<th style='padding:8px 14px;text-align:left'>Model</th>{headers}"
        f"</tr></thead><tbody>{rows}</tbody></table>"
        "<p style='font-size:12px;color:#888;margin-top:6px'>🏆 = best in category</p>"
    )


def make_confusion_matrix_chart(metrics: dict, y_test: np.ndarray) -> plt.Figure:
    """Plot confusion matrices for all models in a single figure."""
    n      = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")

    if n == 1:
        axes = [axes]

    for ax, (name, m) in zip(axes, metrics.items()):
        cm    = confusion_matrix(y_test, m["y_pred"])
        color = MODEL_COLORS[name]

        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Rejected", "Approved"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Rejected", "Approved"], fontsize=8)

        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=14, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.tight_layout()
    return fig


def make_roc_chart(metrics: dict, y_test: np.ndarray) -> plt.Figure:
    """Plot ROC curves for all models on a single chart."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for name, m in metrics.items():
        fpr, tpr, _ = roc_curve(y_test, m["y_prob"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={m['ROC-AUC']:.3f})",
                color=MODEL_COLORS[name], linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def make_metrics_bar_chart(metrics: dict) -> plt.Figure:
    """Bar chart comparing all metrics across models."""
    metric_keys  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    model_names  = list(metrics.keys())
    x            = np.arange(len(metric_keys))
    width        = 0.18

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, name in enumerate(model_names):
        vals = [metrics[name][m] for m in metric_keys]
        ax.bar(x + i * width, vals, width, label=name,
               color=MODEL_COLORS[name], zorder=3)

    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(metric_keys, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Metrics Comparison", fontsize=13, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)
    plt.tight_layout()
    return fig
