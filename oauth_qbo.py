"""
QuickBooks Online OAuth 2.0 helper.

Handles the authorization-code flow against Intuit's OAuth endpoints and
persists the resulting tokens (keyed by realm/company ID) via token_store,
so the FastAPI app can fetch a valid access token for any connected
customer/company without re-authorizing on every request.

Token storage itself (local JSON file for dev, encrypted Postgres for
multi-tenant production) is handled by token_store.py — see that module
for how to switch between them (set DATABASE_URL to use Postgres).
"""
import os
import secrets
import time
from urllib.parse import urlencode

import httpx

import token_store

# These are Intuit's fixed OAuth endpoints (not sandbox-specific — the
# environment is determined by which client_id/secret and API host you use,
# not by the OAuth endpoints themselves).
AUTHORIZE_URL = "https://appcenter.intuit.com/connect/oauth2"
TOKEN_URL = "https://oauth.platform.intuit.com/oauth2/v1/tokens/bearer"

QBO_CLIENT_ID = os.getenv("QBO_CLIENT_ID", "")
QBO_CLIENT_SECRET = os.getenv("QBO_CLIENT_SECRET", "")
QBO_REDIRECT_URI = os.getenv("QBO_REDIRECT_URI", "http://localhost:8000/callback")
QBO_SCOPE = os.getenv("QBO_SCOPE", "com.intuit.quickbooks.accounting")

# In-memory CSRF state for a single-process deployment, mapping the random
# state token to the alert email the customer gave us before being sent to
# QuickBooks. If you ever run more than one app instance behind a load
# balancer, move this to a shared store (e.g. Redis) keyed by state, with a
# short TTL, instead of a local dict.
_pending_states: dict[str, str | None] = {}


def _require_client_credentials() -> None:
    if not QBO_CLIENT_ID or not QBO_CLIENT_SECRET:
        raise RuntimeError(
            "QBO_CLIENT_ID and QBO_CLIENT_SECRET must be set as environment "
            "variables (copy them from the Intuit Developer Portal's Keys & "
            "Credentials page into your .env file)."
        )


def build_authorize_url(alert_email: str | None = None) -> str:
    """Builds the URL to send the user's browser to for QuickBooks consent.

    alert_email is the address this customer wants fraud alerts sent to;
    it's carried through the OAuth state and saved alongside their tokens
    once they approve the connection.
    """
    _require_client_credentials()
    state = secrets.token_urlsafe(24)
    _pending_states[state] = alert_email

    params = {
        "client_id": QBO_CLIENT_ID,
        "redirect_uri": QBO_REDIRECT_URI,
        "response_type": "code",
        "scope": QBO_SCOPE,
        "state": state,
    }
    return f"{AUTHORIZE_URL}?{urlencode(params)}"


async def exchange_code_for_tokens(code: str, realm_id: str, state: str) -> dict:
    """Exchanges an authorization code for access/refresh tokens and saves
    them to the local token store, keyed by realm_id."""
    _require_client_credentials()

    if state not in _pending_states:
        raise ValueError("Unrecognized or already-used OAuth state parameter.")
    alert_email = _pending_states.pop(state)

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": QBO_REDIRECT_URI,
            },
            auth=(QBO_CLIENT_ID, QBO_CLIENT_SECRET),
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        payload = resp.json()

    tokens = {
        "access_token": payload["access_token"],
        "refresh_token": payload["refresh_token"],
        # expires_in is seconds from now; store an absolute expiry instead
        # so later reads don't need to know when the response arrived.
        "expires_at": time.time() + payload.get("expires_in", 3600),
        "alert_email": alert_email,
    }

    await token_store.save_tokens(realm_id, tokens)
    return tokens


async def refresh_access_token(realm_id: str) -> dict:
    """Uses the stored refresh_token to get a new access_token for realm_id."""
    _require_client_credentials()
    record = await token_store.get_tokens(realm_id)
    if not record or "refresh_token" not in record:
        raise RuntimeError(
            f"No stored refresh token for realm {realm_id}. Visit /connect to "
            "authorize this QuickBooks company first."
        )

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": record["refresh_token"],
            },
            auth=(QBO_CLIENT_ID, QBO_CLIENT_SECRET),
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        payload = resp.json()

    tokens = {
        "access_token": payload["access_token"],
        # QuickBooks rotates the refresh token on every refresh; always
        # store the new one, not the old one.
        "refresh_token": payload["refresh_token"],
        "expires_at": time.time() + payload.get("expires_in", 3600),
    }
    await token_store.save_tokens(realm_id, tokens)
    return tokens


async def get_valid_access_token(realm_id: str) -> str:
    """Returns a usable access token for realm_id, refreshing it first if
    it's expired or close to expiring."""
    record = await token_store.get_tokens(realm_id)

    if not record:
        raise RuntimeError(
            f"No tokens stored for realm {realm_id}. Visit /connect to "
            "authorize this QuickBooks company first."
        )

    # Refresh a little early (60s buffer) to avoid a race against expiry.
    if record["expires_at"] <= time.time() + 60:
        record = await refresh_access_token(realm_id)

    return record["access_token"]
