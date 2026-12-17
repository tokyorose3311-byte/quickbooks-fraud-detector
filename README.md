# B2B Fraud Detection

A prototype that scores incoming QuickBooks Online bills for fraud risk
(business-email-compromise style vendor takeovers, brand-new vendors
paid unusually large amounts, off-hours submissions, etc.) and emails
an alert when a bill looks suspicious.

## How it works

- **`train.py`** trains a `RandomForestClassifier` on synthetic invoice
  data and saves it to `b2b_fraud_model.pkl`.
- **`quickbooks_client.py`** fetches a Bill and its Vendor from the
  QuickBooks API, builds the feature set the model expects, and can
  send an SMTP email alert.
- **`app.py`** is the FastAPI service. It exposes:
  - `GET /` – health check
  - `POST /score-invoice` – score a single invoice (pass the features directly)
  - `POST /webhooks/quickbooks` – QuickBooks webhook receiver; verifies
    Intuit's signature, scores new/updated Bills automatically, and
    emails an alert above the risk threshold

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in your real values
python train.py             # generates b2b_fraud_model.pkl
uvicorn app:app --reload
```

Test it:

```bash
curl -X POST "http://127.0.0.1:8000/score-invoice" \
  -H "Content-Type: application/json" \
  -d '{
    "amount_vs_vendor_avg": 2.4,
    "bank_account_changed": 1,
    "vendor_age_days": 400,
    "is_weekend_or_night": 1,
    "email_domain_mismatch": 0
  }'
```

Expected response:

```json
{
  "fraud_risk_percent": 89.5,
  "recommended_action": "HOLD_PAYMENT"
}
```

## Docker

```bash
docker build -t b2b-fraud-detector .
docker run -p 8000:8000 --env-file .env b2b-fraud-detector
```

The model is trained during the image build (`RUN python train.py` in
the Dockerfile), so the `.pkl` file never needs to be committed to git.

## Environment variables

See `.env.example`. At minimum, the `/webhooks/quickbooks` endpoint
needs `INTUIT_WEBHOOK_TOKEN` (from the Intuit Developer Portal) set, or
every webhook request is rejected — there is no insecure default.

## Connecting a QuickBooks company

Visit `GET /connect?alert_email=you@example.com` in a browser — it
redirects to QuickBooks' consent screen. The `alert_email` is where
fraud alerts for *this* company will be sent; it's carried through the
OAuth flow and saved alongside that company's tokens, so each connected
customer gets their own alerts rather than everyone sharing one inbox.
`alert_email` is optional — a connection made without it falls back to
`ALERT_RECIPIENT_EMAIL` (see "Known limitations" below).

Once approved, QuickBooks redirects back to `GET /callback` (must
match a redirect URI registered for your app in the Developer Portal),
which exchanges the code for tokens and stores them, with the
alert_email. `oauth_qbo.py` auto-refreshes the access token when it's
close to expiring, using `token_store.py` underneath — a refresh never
overwrites the saved alert_email.

## Token storage

`token_store.py` picks a backend automatically:

- **No `DATABASE_URL` set** — tokens go in a local `qbo_tokens.json`
  file, unencrypted. Fine for solo development against the sandbox;
  not appropriate for real customer tokens.
- **`DATABASE_URL` set** — tokens go in Postgres, one row per `realm_id`,
  with `access_token`/`refresh_token` encrypted at rest (Fernet
  symmetric encryption) using `TOKEN_ENCRYPTION_KEY`. The table is
  created automatically on first use (see `SCHEMA_SQL` in
  `token_store.py` if you'd rather run the migration yourself).

Generate your own encryption key — never reuse an example value:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Put the result in `.env` as `TOKEN_ENCRYPTION_KEY`, and keep it out of
version control and out of the database itself — if the key and the
encrypted tokens are ever stored together, encryption buys you nothing.

## What was fixed from the original draft

This repo cleans up a few things that would have broken or weakened
the original prototype:

- `QBO_BASE_URL` was set to `https://intuit.com`, which isn't a real
  QuickBooks API host — it now points at the correct sandbox/production
  API hosts, switchable via `QBO_ENVIRONMENT`.
- `SMTP_SERVER` defaulted to `https://gmail.com` (a URL), which
  `smtplib.SMTP()` can't use as a hostname — it now defaults to
  `smtp.gmail.com`.
- The webhook's HMAC signature check had a broken line/indentation that
  would have raised a `NameError` at runtime — rewritten and covered by
  a fail-closed default (no verifier token set = reject, not trust).
- `vendor_id` and other QuickBooks-supplied IDs are now validated
  before being interpolated into the QBO query string, rather than
  trusted as-is.
- The app now fails fast with a clear message if `b2b_fraud_model.pkl`
  is missing, instead of crashing on import with a bare `FileNotFoundError`.
- Vendor/bill timestamp parsing no longer assumes fields are always
  present.
- A bad bill in the webhook loop no longer crashes the whole handler —
  QuickBooks needs a `200 OK` within 3 seconds regardless.
- The original synthetic training data produced so few fraud-labeled
  rows (under 1% of 2000 samples) that the model didn't reliably learn
  the pattern — running the original training code verbatim actually
  scored the "suspicious invoice" example at 0%, not the 99% the draft
  claimed. `train.py` now generates more data with a higher fraud rate
  and trains with `class_weight="balanced"`, which reliably separates
  the suspicious and routine example invoices (see `tests/test_model.py`).

## Security notes

- **`GET /alerts` is authenticated.** Send `X-API-Key: <ALERTS_API_KEY>`
  (generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`).
  While `ALERTS_API_KEY` is unset the endpoint answers `503` — fail closed.
- **OAuth `state` is single-use and expires after 10 minutes**, and on
  `/callback` the fresh token is verified against the `realmId` it claims
  (a `companyinfo` call with the new token) before anything is stored, so
  a crafted callback can't park a token under the wrong company.
- **Webhook events are deduplicated by (realm, bill, operation) for 10
  minutes and scored in a background task**, so the handler returns its
  200 inside Intuit's 3-second window and Intuit's at-least-once retries
  don't double-alert. Both the dedup cache and the OAuth state dict are
  in-memory: run more than one instance behind a load balancer and move
  them to a shared store (e.g. Redis).

## Known limitations (read before going to production)

- **The model is trained on synthetic data labeled by the same rules
  it's meant to detect.** It currently demonstrates the pipeline, not
  a model that has learned fraud patterns from real invoices. Retrain
  it on your own historical (ideally confirmed-fraud-labeled) billing
  data before relying on its scores.
- **Alert recipient is now per-customer**, saved as `alert_email` on
  `qbo_tokens` when a company connects via `/connect?alert_email=...`.
  `ALERT_RECIPIENT_EMAIL` still exists only as a fallback for a company
  that connected before an email was collected, or didn't supply one.
  Consider requiring `alert_email` (reject `/connect` without it) once
  you're past your own sandbox testing.
- **`email_domain_mismatch` is currently hard-coded to 0.** Wire up
  real email-header/domain comparison if you want that signal to mean
  anything.
- This is a fraud *triage* tool, not an auto-blocker: it recommends
  holding a payment for human review, and never releases or blocks
  funds itself.
