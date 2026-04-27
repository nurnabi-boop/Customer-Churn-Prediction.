"""Train and compare churn prediction models."""
import json
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).parent))
import config
from src.data_loader import load_data, split_data
from src.evaluate import evaluate, plot_feature_importance, plot_roc_curves
from src.pipeline import build_pipelines


def main():
    print("=== Customer Churn Prediction ===\n")

    df = load_data(config.DATA_DIR / "churn.csv")
    print(f"Dataset: {len(df):,} rows | Churn rate: {df[config.TARGET].mean():.1%}\n")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}\n")

    pipelines = build_pipelines()
    trained: dict = {}
    cv_results: dict = {}

    for name, pipe in pipelines.items():
        print(f"Training {name}...")
        scores = cross_val_score(
            pipe, X_train, y_train,
            cv=config.CV_FOLDS, scoring=config.SCORING, n_jobs=-1,
        )
        cv_results[name] = {"mean": round(scores.mean(), 4), "std": round(scores.std(), 4)}
        print(f"  CV {config.SCORING}: {scores.mean():.4f} ± {scores.std():.4f}")

        pipe.fit(X_train, y_train)
        trained[name] = pipe

    print("\n--- Validation metrics ---")
    val_metrics: dict = {}
    for name, model in trained.items():
        metrics = evaluate(name, model, X_val, y_val, config.MODELS_DIR / "eval")
        val_metrics[name] = metrics
        print(f"{name:25s}  AUC={metrics['roc_auc']}  F1={metrics['f1_churn']}  Recall={metrics['recall_churn']}")

    best_name = max(val_metrics, key=lambda k: val_metrics[k]["roc_auc"])
    best_model = trained[best_name]
    print(f"\nBest model: {best_name}")

    print("\n--- Test metrics (best model) ---")
    test_metrics = evaluate(best_name, best_model, X_test, y_test, config.MODELS_DIR / "eval")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

    config.MODELS_DIR.mkdir(exist_ok=True)
    for name, model in trained.items():
        joblib.dump(model, config.MODELS_DIR / f"{name}.pkl")

    summary = {"cv": cv_results, "val": val_metrics, "test": {best_name: test_metrics}, "best": best_name}
    with open(config.MODELS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_roc_curves(trained, X_test, y_test, config.MODELS_DIR / "eval")

    preprocessor = best_model.named_steps["preprocessor"]
    feature_names = (
        config.NUMERIC_FEATURES
        + list(preprocessor.named_transformers_["cat"].get_feature_names_out(config.CATEGORICAL_FEATURES))
    )
    plot_feature_importance(best_model, feature_names, config.MODELS_DIR / "eval", best_name)

    print("\nDone. Models saved to models/")


if __name__ == "__main__":
    main()
