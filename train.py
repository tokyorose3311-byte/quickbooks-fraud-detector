"""
Trains the B2B invoice fraud-detection model on synthetic data and
saves it to b2b_fraud_model.pkl.

Run this once before starting the API (and the Dockerfile runs it
automatically at build time), so you never have to commit a binary
.pkl file to git:

    python train.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

RANDOM_SEED = 42
N_SAMPLES = 8000
MODEL_PATH = "b2b_fraud_model.pkl"


def build_training_data(n_samples: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    data = pd.DataFrame({
        "amount_vs_vendor_avg": rng.normal(1.0, 0.35, n_samples).clip(min=0.1),
        "bank_account_changed": rng.choice([0, 1], n_samples, p=[0.88, 0.12]),
        "vendor_age_days": rng.integers(1, 1500, n_samples),
        "is_weekend_or_night": rng.choice([0, 1], n_samples, p=[0.85, 0.15]),
        "email_domain_mismatch": rng.choice([0, 1], n_samples, p=[0.93, 0.07]),
    })

    # Label rows that match realistic B2B fraud patterns (business email
    # compromise / vendor takeover, brand-new vendor paid an unusually
    # large amount, etc.)
    fraud_conditions = (
        ((data["bank_account_changed"] == 1) & (data["amount_vs_vendor_avg"] > 1.4))
        | ((data["email_domain_mismatch"] == 1) & (data["is_weekend_or_night"] == 1))
        | ((data["vendor_age_days"] < 21) & (data["amount_vs_vendor_avg"] > 1.8))
    )
    data["is_fraud"] = np.where(fraud_conditions, 1, 0)
    return data


def main():
    data = build_training_data(N_SAMPLES, RANDOM_SEED)
    X = data.drop(columns=["is_fraud"])
    y = data["is_fraud"]

    # class_weight="balanced" matters here: fraud is intentionally rare in
    # the synthetic data (~2-3%), and an unweighted forest tends to under-
    # predict the minority class.
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_SEED,
        class_weight="balanced",
        min_samples_leaf=3,
    )
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    print(f"Model trained on {len(data)} synthetic samples "
          f"({y.sum()} flagged as fraud) and saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
