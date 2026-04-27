from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Data
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42

# Training
CV_FOLDS = 5
SCORING = "roc_auc"

# Features
NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_products", "num_support_tickets",
]
CATEGORICAL_FEATURES = [
    "gender", "contract_type", "payment_method",
    "internet_service", "tech_support",
]
TARGET = "churned"
