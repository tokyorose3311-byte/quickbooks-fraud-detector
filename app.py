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
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

import oauth_qbo
import token_store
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


@app.get("/connect")
def connect_quickbooks(alert_email: str | None = None):
    """Start the OAuth flow: sends the browser to QuickBooks' consent page.

    Pass ?alert_email=you@example.com so fraud alerts for this company go
    to the right inbox once it's connected.
    """
    return RedirectResponse(oauth_qbo.build_authorize_url(alert_email=alert_email))


@app.get("/callback")
async def quickbooks_callback(code: str, realmId: str, state: str):
    """QuickBooks redirects here after the user approves access. Exchanges
    the authorization code for tokens and stores them for this realm."""
    try:
        tokens = await oauth_qbo.exchange_code_for_tokens(code=code, realm_id=realmId, state=state)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("OAuth token exchange failed for realm %s", realmId)
        raise HTTPException(status_code=502, detail="Token exchange with QuickBooks failed")

    backend = "Postgres (encrypted)" if token_store.DATABASE_URL else "local JSON file"
    saved_alert_email = tokens.get("alert_email")
    return {
        "status": "connected",
        "realm_id": realmId,
        "message": f"QuickBooks company connected. Tokens stored in: {backend}. This app will auto-refresh them.",
        "alert_email_saved": saved_alert_email,
        "alert_email_warning": None if saved_alert_email else (
            "No alert_email was provided on /connect — this company will fall back to "
            "ALERT_RECIPIENT_EMAIL (if set) for fraud alerts."
        ),
    }


@app.get("/alerts")
async def list_fraud_alerts(realm_id: str | None = None, limit: int = 50):
    """Returns the most recent high-risk bills that were scored, newest
    first — including whether the alert email actually sent. Pass
    ?realm_id=... to filter to one connected company."""
    alerts = await token_store.get_fraud_alerts(realm_id=realm_id, limit=limit)
    return {"count": len(alerts), "alerts": alerts}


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
                try:
                    token_record = await token_store.get_tokens(realm_id)
                    customer_qbo_token = await oauth_qbo.get_valid_access_token(realm_id)
                except RuntimeError:
                    logger.error(
                        "No QuickBooks tokens for realm %s; visit /connect to authorize "
                        "this company first. Skipping Bill %s.", realm_id, entity_id,
                    )
                    continue

                # Each connected company has its own alert_email, saved when
                # they connected via /connect?alert_email=.... Fall back to
                # ALERT_RECIPIENT_EMAIL only as an admin safety net for a
                # company that connected before that was collected.
                owner_email = (token_record or {}).get("alert_email") or os.getenv("ALERT_RECIPIENT_EMAIL")

                if not owner_email:
                    logger.error(
                        "No alert email for realm %s (none saved for this company, and "
                        "ALERT_RECIPIENT_EMAIL not set); skipping Bill %s.",
                        realm_id, entity_id,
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
                        email_sent, email_error = False, None
                        try:
                            send_fraud_alert(
                                owner_email=owner_email,
                                vendor_name=bill_data["vendor_name"],
                                amount=bill_data["total_amt"],
                                risk_percent=risk_percent,
                            )
                            email_sent = True
                        except Exception as exc:
                            # Don't let a mail failure skip the database
                            # record — that record is how you'd notice the
                            # email never went out in the first place.
                            email_error = str(exc)
                            logger.exception("Failed to send fraud alert email for Bill %s", entity_id)

                        await token_store.log_fraud_alert(
                            realm_id=realm_id,
                            bill_id=entity_id,
                            vendor_name=bill_data["vendor_name"],
                            amount=bill_data["total_amt"],
                            risk_percent=risk_percent,
                            alert_email=owner_email,
                            email_sent=email_sent,
                            email_error=email_error,
                        )
                except Exception:
                    # Never let one bad bill crash the webhook handler —
                    # QuickBooks needs a 200 OK within 3 seconds regardless.
                    logger.exception("Failed to score/alert on Bill %s", entity_id)

            elif entity_name == "Vendor" and operation == "Update":
                logger.info("Vendor %s updated for realm %s (possible BEC takeover check)", entity_id, realm_id)

    # QuickBooks requires a 200 OK response within 3 seconds
    return {"status": "received"}
