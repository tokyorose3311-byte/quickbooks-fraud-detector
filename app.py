"""
B2B Fraud Detection API.

Exposes:
  GET  /                     - health check
  POST /score-invoice        - score a single invoice's fraud risk
  POST /webhooks/quickbooks  - QuickBooks Online webhook receiver that
                                scores incoming Bills automatically and
                                emails an alert on high-risk bills
"""
import base64
import hashlib
import hmac
import logging
import os

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from quickbooks_client import fetch_and_extract_features, send_fraud_alert

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("b2b-fraud-detector")

MODEL_PATH = "b2b_fraud_model.pkl"
HIGH_RISK_THRESHOLD = 0.70

# Set this in your environment variables from the Intuit Developer Portal
# (Webhooks -> Verifier Token). There is no safe default: if it's not set,
# every webhook request is rejected rather than silently trusted.
INTUIT_VERIFIER_TOKEN = os.getenv("INTUIT_WEBHOOK_TOKEN")

app = FastAPI(title="B2B Fraud Detection API", version="1.1")

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise RuntimeError(
        f"{MODEL_PATH} not found. Run `python train.py` first to generate the "
        "fraud-detection model before starting the API."
    )


class Invoice(BaseModel):
    amount_vs_vendor_avg: float
    bank_account_changed: int
    vendor_age_days: int
    is_weekend_or_night: int
    email_domain_mismatch: int


def _score(features: dict) -> float:
    data = pd.DataFrame([features])
    return float(model.predict_proba(data)[0][1])


def verify_intuit_signature(payload_bytes: bytes, signature_header: str) -> bool:
    """Verifies that a webhook request genuinely came from QuickBooks."""
    if not INTUIT_VERIFIER_TOKEN:
        logger.error("INTUIT_WEBHOOK_TOKEN is not set; rejecting webhook request.")
        return False
    if not signature_header:
        return False

    digest = hmac.new(
        INTUIT_VERIFIER_TOKEN.encode("utf-8"),
        payload_bytes,
        hashlib.sha256,
    ).digest()
    expected_signature = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected_signature, signature_header)


@app.get("/")
def health_check():
    return {"status": "online", "service": "B2B Fraud Detection API"}


@app.post("/score-invoice")
def score_invoice(invoice: Invoice):
    risk_prob = _score(invoice.model_dump())
    return {
        "fraud_risk_percent": round(risk_prob * 100, 1),
        "recommended_action": "HOLD_PAYMENT" if risk_prob > HIGH_RISK_THRESHOLD else "APPROVE",
    }


@app.post("/webhooks/quickbooks")
async def quickbooks_webhook(
    request: Request,
    intuit_signature: str = Header(None, alias="intuit-signature"),
):
    raw_body = await request.body()

    # 1. Verify Intuit security signature
    if not verify_intuit_signature(raw_body, intuit_signature):
        raise HTTPException(status_code=401, detail="Invalid QuickBooks signature")

    payload = await request.json()

    # 2. Loop through incoming QuickBooks events
    for notification in payload.get("eventNotifications", []):
        realm_id = notification.get("realmId")  # The customer's QuickBooks Company ID
        entities = notification.get("dataChangeEvent", {}).get("entities", [])

        for entity in entities:
            entity_name = entity.get("name")      # e.g. "Bill" or "Vendor"
            entity_id = entity.get("id")           # Record ID in QuickBooks
            operation = entity.get("operation")    # "Create", "Update", or "Delete"

            if entity_name == "Bill" and operation in ("Create", "Update"):
                # NOTE: this prototype reads one shared token/recipient from
                # environment variables. A multi-tenant deployment needs to
                # look up each customer's stored OAuth access_token (and
                # refresh it as needed) and alert recipient by realm_id,
                # typically from a database, rather than from os.getenv().
                customer_qbo_token = os.getenv("QBO_ACCESS_TOKEN")
                owner_email = os.getenv("ALERT_RECIPIENT_EMAIL")

                if not customer_qbo_token or not owner_email:
                    logger.error(
                        "QBO_ACCESS_TOKEN / ALERT_RECIPIENT_EMAIL not configured; "
                        "skipping Bill %s for realm %s", entity_id, realm_id,
                    )
                    continue

                try:
                    bill_data = await fetch_and_extract_features(realm_id, entity_id, customer_qbo_token)
                    risk_prob = _score(bill_data["features"])
                    risk_percent = round(risk_prob * 100, 1)

                    logger.info(
                        "Scored Bill %s for realm %s: %.1f%% fraud risk",
                        entity_id, realm_id, risk_percent,
                    )

                    if risk_percent > HIGH_RISK_THRESHOLD * 100:
                        send_fraud_alert(
                            owner_email=owner_email,
                            vendor_name=bill_data["vendor_name"],
                            amount=bill_data["total_amt"],
                            risk_percent=risk_percent,
                        )
                except Exception:
                    # Never let one bad bill crash the webhook handler —
                    # QuickBooks needs a 200 OK within 3 seconds regardless.
                    logger.exception("Failed to score/alert on Bill %s", entity_id)

            elif entity_name == "Vendor" and operation == "Update":
                logger.info("Vendor %s updated for realm %s (possible BEC takeover check)", entity_id, realm_id)

    # QuickBooks requires a 200 OK response within 3 seconds
    return {"status": "received"}
