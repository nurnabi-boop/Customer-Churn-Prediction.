"""Run inference with the saved best model."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config


def load_best_model():
    summary_path = config.MODELS_DIR / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("No trained model found. Run train.py first.")
    with open(summary_path) as f:
        summary = json.load(f)
    best = summary["best"]
    model = joblib.load(config.MODELS_DIR / f"{best}.pkl")
    print(f"Loaded model: {best}")
    return model


def predict(data: pd.DataFrame) -> pd.DataFrame:
    model = load_best_model()
    probs = model.predict_proba(data)[:, 1]
    preds = model.predict(data)
    return pd.DataFrame({"churned": preds, "churn_probability": probs.round(4)}, index=data.index)


def main():
    from src.data_loader import load_data, split_data

    df = load_data(config.DATA_DIR / "churn.csv")
    _, _, X_test, _, _, y_test = split_data(df)

    results = predict(X_test.head(10))
    results["actual"] = y_test.head(10).values
    print("\nSample predictions:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
