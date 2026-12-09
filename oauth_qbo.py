"""
QuickBooks Online OAuth 2.0 helper.

Handles the authorization-code flow against Intuit's OAuth endpoints and
persists the resulting tokens locally (keyed by realm/company ID) so the
FastAPI app can fetch a valid access token for any connected sandbox
company without re-authorizing on every request.

Token storage is a single local JSON file (QBO_TOKEN_STORE, default
qbo_tokens.json). That's fine for a single developer/sandbox setup; a
multi-tenant production deployment should replace _load_store/_save_store
with real database reads/writes.
"""
import json
import os
import secrets
import time
from pathlib import Path
from urllib.parse import urlencode

import httpx

# These are Intuit's fixed OAuth endpoints (not sandbox-specific — the
# environment is determined by which client_id/secret and API host you use,
# not by the OAuth endpoints themselves).
AUTHORIZE_URL = "https://appcenter.intuit.com/connect/oauth2"
TOKEN_URL = "https://oauth.platform.intuit.com/oauth2/v1/tokens/bearer"

QBO_CLIENT_ID = os.getenv("QBO_CLIENT_ID", "")
QBO_CLIENT_SECRET = os.getenv("QBO_CLIENT_SECRET", "")
QBO_REDIRECT_URI = os.getenv("QBO_REDIRECT_URI", "http://localhost:8000/callback")
QBO_SCOPE = os.getenv("QBO_SCOPE", "com.intuit.quickbooks.accounting")

TOKEN_STORE_PATH = Path(os.getenv("QBO_TOKEN_STORE", "qbo_tokens.json"))

# In-memory CSRF state for the single-user local flow. A multi-user
# deployment should store this server-side per session instead.
_pending_states: set[str] = set()


def _require_client_credentials() -> None:
    if not QBO_CLIENT_ID or not QBO_CLIENT_SECRET:
        raise RuntimeError(
            "QBO_CLIENT_ID and QBO_CLIENT_SECRET must be set as environment "
            "variables (copy them from the Intuit Developer Portal's Keys & "
            "Credentials page into your .env file)."
        )


def _load_store() -> dict:
    if TOKEN_STORE_PATH.exists():
        return json.loads(TOKEN_STORE_PATH.read_text())
    return {}


def _save_store(store: dict) -> None:
    TOKEN_STORE_PATH.write_text(json.dumps(store, indent=2))
    try:
        os.chmod(TOKEN_STORE_PATH, 0o600)
    except OSError:
        pass  # best-effort on platforms where chmod isn't meaningful


def build_authorize_url() -> str:
    """Builds the URL to send the user's browser to for QuickBooks consent."""
    _require_client_credentials()
    state = secrets.token_urlsafe(24)
    _pending_states.add(state)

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
    _pending_states.discard(state)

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
    }

    store = _load_store()
    store[realm_id] = tokens
    _save_store(store)
    return tokens


async def refresh_access_token(realm_id: str) -> dict:
    """Uses the stored refresh_token to get a new access_token for realm_id."""
    _require_client_credentials()
    store = _load_store()
    record = store.get(realm_id)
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
    store[realm_id] = tokens
    _save_store(store)
    return tokens


async def get_valid_access_token(realm_id: str) -> str:
    """Returns a usable access token for realm_id, refreshing it first if
    it's expired or close to expiring."""
    store = _load_store()
    record = store.get(realm_id)

    if not record:
        raise RuntimeError(
            f"No tokens stored for realm {realm_id}. Visit /connect to "
            "authorize this QuickBooks company first."
        )

    # Refresh a little early (60s buffer) to avoid a race against expiry.
    if record["expires_at"] <= time.time() + 60:
        record = await refresh_access_token(realm_id)

    return record["access_token"]
