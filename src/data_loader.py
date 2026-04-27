import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import config


def generate_synthetic_data(n_samples: int = 5000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, n_samples)
    monthly_charges = rng.uniform(20, 120, n_samples)

    df = pd.DataFrame({
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": tenure * monthly_charges * rng.uniform(0.9, 1.1, n_samples),
        "num_products": rng.integers(1, 5, n_samples),
        "num_support_tickets": rng.integers(0, 10, n_samples),
        "gender": rng.choice(["Male", "Female"], n_samples),
        "contract_type": rng.choice(["Month-to-month", "One year", "Two year"], n_samples, p=[0.55, 0.25, 0.20]),
        "payment_method": rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n_samples),
        "internet_service": rng.choice(["DSL", "Fiber optic", "No"], n_samples, p=[0.35, 0.45, 0.20]),
        "tech_support": rng.choice(["Yes", "No", "No internet service"], n_samples),
    })

    # Churn probability driven by real-world signals
    churn_score = (
        (df["contract_type"] == "Month-to-month").astype(float) * 0.4
        + (df["tenure"] < 12).astype(float) * 0.25
        + (df["num_support_tickets"] > 5).astype(float) * 0.2
        + (df["internet_service"] == "Fiber optic").astype(float) * 0.1
        + rng.uniform(0, 0.15, n_samples)
    )
    df["churned"] = (churn_score > 0.45).astype(int)
    return df


def load_data(path: Path | None = None) -> pd.DataFrame:
    if path is None or not path.exists():
        print("No data file found — generating synthetic dataset.")
        df = generate_synthetic_data()
        config.DATA_DIR.mkdir(exist_ok=True)
        out = config.DATA_DIR / "churn.csv"
        df.to_csv(out, index=False)
        print(f"Saved to {out}")
        return df
    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=config.VAL_SIZE / (1 - config.TEST_SIZE),
        random_state=config.RANDOM_STATE,
        stratify=y_train,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
