"""
Token storage backend for QuickBooks OAuth tokens.

Two backends, chosen automatically:

- **Postgres** (used when DATABASE_URL is set) — one encrypted row per
  connected customer (realm_id), suitable for a real multi-tenant
  deployment. access_token and refresh_token are encrypted at rest with
  Fernet (symmetric encryption) using TOKEN_ENCRYPTION_KEY; the key itself
  lives only in your environment, never in the database.
- **Local JSON file** (used when DATABASE_URL is not set) — the original
  single-developer/sandbox behavior, unencrypted, for quick local testing
  only. Not suitable for real customer data.

Both backends expose the same three async functions so oauth_qbo.py
doesn't need to know which one is active:
    get_tokens(realm_id) -> dict | None
    save_tokens(realm_id, tokens: dict) -> None
    delete_tokens(realm_id) -> None

`tokens` is always {"access_token": str, "refresh_token": str, "expires_at": float}.
"""
import json
import os
from pathlib import Path
from typing import Optional

DATABASE_URL = os.getenv("DATABASE_URL", "")
JSON_STORE_PATH = Path(os.getenv("QBO_TOKEN_STORE", "qbo_tokens.json"))

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS qbo_tokens (
    realm_id TEXT PRIMARY KEY,
    access_token_enc BYTEA NOT NULL,
    refresh_token_enc BYTEA NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    alert_email TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE qbo_tokens ADD COLUMN IF NOT EXISTS alert_email TEXT;

CREATE TABLE IF NOT EXISTS fraud_alerts (
    id SERIAL PRIMARY KEY,
    realm_id TEXT NOT NULL,
    bill_id TEXT NOT NULL,
    vendor_name TEXT,
    amount DOUBLE PRECISION,
    risk_percent DOUBLE PRECISION NOT NULL,
    alert_email TEXT,
    email_sent BOOLEAN NOT NULL,
    email_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS fraud_alerts_realm_id_idx ON fraud_alerts (realm_id);
CREATE INDEX IF NOT EXISTS fraud_alerts_created_at_idx ON fraud_alerts (created_at);
"""


# --------------------------------------------------------------------------
# Encryption helpers (Postgres backend only — the JSON file backend is for
# local dev convenience and intentionally left unencrypted/out of scope for
# "real customer data").
# --------------------------------------------------------------------------
def _get_fernet():
    from cryptography.fernet import Fernet

    key = os.getenv("TOKEN_ENCRYPTION_KEY")
    if not key:
        raise RuntimeError(
            "TOKEN_ENCRYPTION_KEY is not set. Generate one with:\n"
            "  python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\"\n"
            "and put it in your .env — never commit it, and never reuse the one "
            "from an example or another project."
        )
    return Fernet(key.encode() if isinstance(key, str) else key)


# --------------------------------------------------------------------------
# Postgres backend
# --------------------------------------------------------------------------
async def _pg_pool():
    import asyncpg

    # A fresh connection per call is simplest and fine at this traffic level;
    # swap for a long-lived asyncpg.Pool created at app startup if this ever
    # needs to handle real concurrent load.
    return await asyncpg.connect(DATABASE_URL)


async def _pg_ensure_schema() -> None:
    conn = await _pg_pool()
    try:
        await conn.execute(SCHEMA_SQL)
    finally:
        await conn.close()


async def _pg_get_tokens(realm_id: str) -> Optional[dict]:
    fernet = _get_fernet()
    conn = await _pg_pool()
    try:
        row = await conn.fetchrow(
            "SELECT access_token_enc, refresh_token_enc, expires_at, alert_email "
            "FROM qbo_tokens WHERE realm_id = $1",
            realm_id,
        )
    finally:
        await conn.close()

    if row is None:
        return None

    return {
        "access_token": fernet.decrypt(bytes(row["access_token_enc"])).decode(),
        "refresh_token": fernet.decrypt(bytes(row["refresh_token_enc"])).decode(),
        "expires_at": row["expires_at"],
        "alert_email": row["alert_email"],
    }


async def _pg_save_tokens(realm_id: str, tokens: dict) -> None:
    fernet = _get_fernet()
    access_enc = fernet.encrypt(tokens["access_token"].encode())
    refresh_enc = fernet.encrypt(tokens["refresh_token"].encode())
    alert_email = tokens.get("alert_email")

    conn = await _pg_pool()
    try:
        if alert_email is not None:
            # A fresh /connect always supplies alert_email (even if it's
            # None from the form), so update it along with the tokens.
            await conn.execute(
                """
                INSERT INTO qbo_tokens (realm_id, access_token_enc, refresh_token_enc, expires_at, alert_email, updated_at)
                VALUES ($1, $2, $3, $4, $5, now())
                ON CONFLICT (realm_id) DO UPDATE
                    SET access_token_enc = EXCLUDED.access_token_enc,
                        refresh_token_enc = EXCLUDED.refresh_token_enc,
                        expires_at = EXCLUDED.expires_at,
                        alert_email = EXCLUDED.alert_email,
                        updated_at = now()
                """,
                realm_id, access_enc, refresh_enc, tokens["expires_at"], alert_email,
            )
        else:
            # A token refresh (no alert_email in the payload) must never
            # overwrite the previously-saved alert_email with NULL.
            await conn.execute(
                """
                INSERT INTO qbo_tokens (realm_id, access_token_enc, refresh_token_enc, expires_at, updated_at)
                VALUES ($1, $2, $3, $4, now())
                ON CONFLICT (realm_id) DO UPDATE
                    SET access_token_enc = EXCLUDED.access_token_enc,
                        refresh_token_enc = EXCLUDED.refresh_token_enc,
                        expires_at = EXCLUDED.expires_at,
                        updated_at = now()
                """,
                realm_id, access_enc, refresh_enc, tokens["expires_at"],
            )
    finally:
        await conn.close()


async def _pg_delete_tokens(realm_id: str) -> None:
    conn = await _pg_pool()
    try:
        await conn.execute("DELETE FROM qbo_tokens WHERE realm_id = $1", realm_id)
    finally:
        await conn.close()


async def _pg_log_fraud_alert(
    realm_id: str,
    bill_id: str,
    vendor_name: Optional[str],
    amount: Optional[float],
    risk_percent: float,
    alert_email: Optional[str],
    email_sent: bool,
    email_error: Optional[str],
) -> None:
    conn = await _pg_pool()
    try:
        await conn.execute(
            """
            INSERT INTO fraud_alerts
                (realm_id, bill_id, vendor_name, amount, risk_percent, alert_email, email_sent, email_error)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            """,
            realm_id, bill_id, vendor_name, amount, risk_percent, alert_email, email_sent, email_error,
        )
    finally:
        await conn.close()


async def _pg_get_fraud_alerts(realm_id: Optional[str], limit: int) -> list[dict]:
    conn = await _pg_pool()
    try:
        if realm_id:
            rows = await conn.fetch(
                "SELECT * FROM fraud_alerts WHERE realm_id = $1 ORDER BY created_at DESC LIMIT $2",
                realm_id, limit,
            )
        else:
            rows = await conn.fetch(
                "SELECT * FROM fraud_alerts ORDER BY created_at DESC LIMIT $1", limit,
            )
    finally:
        await conn.close()
    return [dict(row) for row in rows]


# --------------------------------------------------------------------------
# Local JSON file backend (dev/sandbox only)
# --------------------------------------------------------------------------
def _json_load_store() -> dict:
    if JSON_STORE_PATH.exists():
        return json.loads(JSON_STORE_PATH.read_text())
    return {}


def _json_save_store(store: dict) -> None:
    JSON_STORE_PATH.write_text(json.dumps(store, indent=2))
    try:
        os.chmod(JSON_STORE_PATH, 0o600)
    except OSError:
        pass


async def _json_get_tokens(realm_id: str) -> Optional[dict]:
    return _json_load_store().get(realm_id)


async def _json_save_tokens(realm_id: str, tokens: dict) -> None:
    store = _json_load_store()
    if tokens.get("alert_email") is None and realm_id in store:
        # Don't let a refresh (no alert_email supplied) wipe out the one
        # saved during /connect.
        tokens = {**tokens, "alert_email": store[realm_id].get("alert_email")}
    store[realm_id] = tokens
    _json_save_store(store)


async def _json_delete_tokens(realm_id: str) -> None:
    store = _json_load_store()
    store.pop(realm_id, None)
    _json_save_store(store)


# Local-dev fallback log, used only when DATABASE_URL is not set.
FRAUD_ALERTS_LOG_PATH = Path(os.getenv("FRAUD_ALERTS_LOG", "fraud_alerts.json"))


def _json_load_alerts() -> list[dict]:
    if FRAUD_ALERTS_LOG_PATH.exists():
        return json.loads(FRAUD_ALERTS_LOG_PATH.read_text())
    return []


async def _json_log_fraud_alert(**kwargs) -> None:
    import time

    alerts = _json_load_alerts()
    kwargs["created_at"] = time.time()
    alerts.append(kwargs)
    FRAUD_ALERTS_LOG_PATH.write_text(json.dumps(alerts, indent=2))


async def _json_get_fraud_alerts(realm_id: Optional[str], limit: int) -> list[dict]:
    alerts = _json_load_alerts()
    if realm_id:
        alerts = [a for a in alerts if a.get("realm_id") == realm_id]
    return list(reversed(alerts))[:limit]


# --------------------------------------------------------------------------
# Public API — dispatches to whichever backend is configured
# --------------------------------------------------------------------------
_schema_checked = False


async def get_tokens(realm_id: str) -> Optional[dict]:
    if DATABASE_URL:
        global _schema_checked
        if not _schema_checked:
            await _pg_ensure_schema()
            _schema_checked = True
        return await _pg_get_tokens(realm_id)
    return await _json_get_tokens(realm_id)


async def save_tokens(realm_id: str, tokens: dict) -> None:
    if DATABASE_URL:
        global _schema_checked
        if not _schema_checked:
            await _pg_ensure_schema()
            _schema_checked = True
        await _pg_save_tokens(realm_id, tokens)
    else:
        await _json_save_tokens(realm_id, tokens)


async def delete_tokens(realm_id: str) -> None:
    if DATABASE_URL:
        await _pg_delete_tokens(realm_id)
    else:
        await _json_delete_tokens(realm_id)


async def log_fraud_alert(
    realm_id: str,
    bill_id: str,
    vendor_name: Optional[str],
    amount: Optional[float],
    risk_percent: float,
    alert_email: Optional[str],
    email_sent: bool,
    email_error: Optional[str] = None,
) -> None:
    """Records one scored bill (and whether its alert email actually went
    out) so you have a permanent history to look back on, independent of
    Render's logs. Never raises — a logging failure must never be allowed
    to break the webhook handler."""
    try:
        if DATABASE_URL:
            global _schema_checked
            if not _schema_checked:
                await _pg_ensure_schema()
                _schema_checked = True
            await _pg_log_fraud_alert(
                realm_id, bill_id, vendor_name, amount, risk_percent,
                alert_email, email_sent, email_error,
            )
        else:
            await _json_log_fraud_alert(
                realm_id=realm_id, bill_id=bill_id, vendor_name=vendor_name,
                amount=amount, risk_percent=risk_percent, alert_email=alert_email,
                email_sent=email_sent, email_error=email_error,
            )
    except Exception:
        import logging

        logging.getLogger("b2b-fraud-detector").exception(
            "Failed to write fraud_alerts log row for Bill %s (realm %s)", bill_id, realm_id,
        )


async def get_fraud_alerts(realm_id: Optional[str] = None, limit: int = 50) -> list[dict]:
    """Returns the most recent logged alerts, newest first."""
    if DATABASE_URL:
        global _schema_checked
        if not _schema_checked:
            await _pg_ensure_schema()
            _schema_checked = True
        return await _pg_get_fraud_alerts(realm_id, limit)
    return await _json_get_fraud_alerts(realm_id, limit)
