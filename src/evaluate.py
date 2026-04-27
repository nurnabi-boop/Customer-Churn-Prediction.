import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)


def evaluate(name: str, model, X, y, output_dir: Path) -> dict:
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)

    metrics = {
        "roc_auc": round(roc_auc_score(y, y_prob), 4),
        "avg_precision": round(average_precision_score(y, y_prob), 4),
    }
    report = classification_report(y, y_pred, output_dict=True)
    metrics["f1_churn"] = round(report["1"]["f1-score"], 4)
    metrics["precision_churn"] = round(report["1"]["precision"], 4)
    metrics["recall_churn"] = round(report["1"]["recall"], 4)

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def plot_roc_curves(models: dict, X, y, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model in models.items():
        y_prob = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, y_prob)
        auc = roc_auc_score(y, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Test Set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)
    print(f"ROC curves saved to {output_dir / 'roc_curves.png'}")


def plot_feature_importance(model, feature_names: list[str], output_dir: Path, name: str) -> None:
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return

    importances = classifier.feature_importances_
    indices = np.argsort(importances)[::-1][:20]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(indices)), importances[indices][::-1])
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top Features — {name}")
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}_feature_importance.png", dpi=150)
    plt.close(fig)
