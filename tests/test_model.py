"""
Minimal smoke tests. Run with: pytest
"""
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "b2b_fraud_model.pkl"


def _ensure_model():
    if not MODEL_PATH.exists():
        subprocess.run([sys.executable, "train.py"], cwd=ROOT, check=True)


def test_model_flags_classic_bec_pattern():
    """A vendor whose bank details just changed, paired with an invoice
    well above that vendor's historical average, should score as high risk."""
    _ensure_model()
    model = joblib.load(MODEL_PATH)

    suspicious_invoice = pd.DataFrame([{
        "amount_vs_vendor_avg": 2.4,
        "bank_account_changed": 1,
        "vendor_age_days": 400,
        "is_weekend_or_night": 1,
        "email_domain_mismatch": 0,
    }])
    risk = model.predict_proba(suspicious_invoice)[0][1]
    assert risk > 0.70


def test_model_passes_routine_invoice():
    """A normal, on-schedule invoice from an established vendor with no
    bank changes should score as low risk."""
    _ensure_model()
    model = joblib.load(MODEL_PATH)

    routine_invoice = pd.DataFrame([{
        "amount_vs_vendor_avg": 1.0,
        "bank_account_changed": 0,
        "vendor_age_days": 400,
        "is_weekend_or_night": 0,
        "email_domain_mismatch": 0,
    }])
    risk = model.predict_proba(routine_invoice)[0][1]
    assert risk < 0.30
