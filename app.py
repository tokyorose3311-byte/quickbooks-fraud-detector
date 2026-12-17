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
from fastapi.responses import HTMLResponse, RedirectResponse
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

# Protects GET /alerts, which exposes fraud-alert history (vendor names,
# bill amounts, risk scores). There is no safe default: if it's not set,
# /alerts refuses every request (fail closed) rather than being silently
# public. Generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))"
ALERTS_API_KEY = os.getenv("ALERTS_API_KEY")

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


def _connected_page(realm_id: str, alert_email: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Connected - BillHawk AI</title>
<style>
  body {{
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: #1C1917; color: #F5F5F4;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    padding: 24px; box-sizing: border-box;
  }}
  .card {{
    max-width: 440px; width: 100%; background: #292524; border: 1px solid #44403C;
    border-radius: 16px; padding: 40px 32px; text-align: center;
  }}
  .check {{
    width: 56px; height: 56px; border-radius: 50%; background: #C2410C;
    display: flex; align-items: center; justify-content: center; margin: 0 auto 20px;
  }}
  h1 {{ font-size: 22px; margin: 0 0 12px; }}
  p {{ color: #A8A29E; line-height: 1.5; margin: 0 0 8px; font-size: 15px; }}
  .meta {{
    margin-top: 24px; padding-top: 20px; border-top: 1px solid #44403C;
    font-size: 13px; color: #78716C; text-align: left;
  }}
  .meta div {{ margin-bottom: 6px; }}
  .meta b {{ color: #D6D3D1; }}
  a.btn {{
    display: inline-block; margin-top: 24px; background: #C2410C; color: #fff;
    text-decoration: none; padding: 12px 24px; border-radius: 8px; font-weight: 600; font-size: 14px;
  }}
  .support {{ margin-top: 20px; font-size: 13px; color: #78716C; }}
  .support a {{ color: #FB923C; text-decoration: none; }}
</style>
</head>
<body>
  <div class="card">
    <div class="check">
      <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="20 6 9 17 4 12"></polyline>
      </svg>
    </div>
    <h1>You're connected</h1>
    <p>BillHawk AI is now watching this QuickBooks company's bills in real time.</p>
    <p>We only ever read your bills and vendors — we can never edit them or move funds.</p>
    <div class="meta">
      <div><b>Company ID:</b> {realm_id}</div>
      <div><b>Fraud alerts go to:</b> {alert_email}</div>
    </div>
    <a class="btn" href="https://billhawkai.store">Back to BillHawk AI</a>
    <div class="support">Need help? <a href="mailto:support@billhawkai.store">support@billhawkai.store</a></div>
  </div>
</body>
</html>"""


@app.get("/callback", response_class=HTMLResponse)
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

    saved_alert_email = tokens.get("alert_email") or os.getenv("ALERT_RECIPIENT_EMAIL")
    alert_email_display = saved_alert_email or "not set — add ALERT_RECIPIENT_EMAIL so alerts have somewhere to go"
    return _connected_page(realm_id=realmId, alert_email=alert_email_display)


@app.get("/alerts")
async def list_fraud_alerts(
    realm_id: str | None = None,
    limit: int = 50,
    x_api_key: str | None = Header(default=None),
):
    """Returns the most recent high-risk bills that were scored, newest
    first — including whether the alert email actually sent. Pass
    ?realm_id=... to filter to one connected company.

    Requires a valid X-API-Key header matching ALERTS_API_KEY. Fails closed:
    if ALERTS_API_KEY isn't configured, every request is rejected rather than
    silently served."""
    if not ALERTS_API_KEY:
        logger.error("ALERTS_API_KEY is not set; refusing /alerts request.")
        raise HTTPException(status_code=503, detail="Alerts endpoint is not configured.")
    if not x_api_key or not hmac.compare_digest(x_api_key, ALERTS_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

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
                    identity_flags = bill_data.get("identity_flags", [])

                    logger.info(
                        "Scored Bill %s for realm %s: %.1f%% fraud risk (%d identity flag(s))",
                        entity_id, realm_id, risk_percent, len(identity_flags),
                    )

                    # Alert when the AI score is high OR a vendor-identity
                    # rule flag fired (missing/malformed contact info, or a
                    # look-alike vendor name) — these catch patterns the
                    # model itself isn't trained to see.
                    if risk_percent > HIGH_RISK_THRESHOLD * 100 or identity_flags:
                        email_sent, email_error = False, None
                        try:
                            send_fraud_alert(
                                owner_email=owner_email,
                                vendor_name=bill_data["vendor_name"],
                                amount=bill_data["total_amt"],
                                risk_percent=risk_percent,
                                identity_flags=identity_flags,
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
