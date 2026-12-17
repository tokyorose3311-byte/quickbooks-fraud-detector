"""
Tests for the /alerts API-key gate and the webhook dedup TTL. Run: pytest

These exercise app.py directly (via TestClient), so the model file must
exist first — train.py is run once up front, same as test_model.py does.
"""
import base64
import hashlib
import hmac
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "b2b_fraud_model.pkl"

if not MODEL_PATH.exists():
    subprocess.run([sys.executable, "train.py"], cwd=ROOT, check=True)

from fastapi.testclient import TestClient  # noqa: E402  (after model exists)

import app as app_module  # noqa: E402
import token_store  # noqa: E402

client = TestClient(app_module.app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Isolate the module-level webhook dedup cache between tests."""
    app_module._recent_webhook_events.clear()
    yield
    app_module._recent_webhook_events.clear()


# --------------------------------------------------------------------------
# /alerts auth
# --------------------------------------------------------------------------

def test_alerts_rejects_everything_while_key_unset(monkeypatch):
    """Fail-closed: no ALERTS_API_KEY configured means 503, even with a
    matching-looking header — the endpoint must never serve fraud history
    unauthenticated."""
    monkeypatch.setattr(app_module, "ALERTS_API_KEY", None)
    assert client.get("/alerts").status_code == 503
    assert client.get("/alerts", headers={"X-API-Key": "anything"}).status_code == 503


def test_alerts_rejects_wrong_and_missing_key(monkeypatch):
    monkeypatch.setattr(app_module, "ALERTS_API_KEY", "test-key-123")
    # no header
    assert client.get("/alerts").status_code == 401
    # wrong value
    assert client.get("/alerts", headers={"X-API-Key": "wrong"}).status_code == 401


def test_alerts_serves_data_with_valid_key(monkeypatch):
    monkeypatch.setattr(app_module, "ALERTS_API_KEY", "test-key-123")
    fake_alerts = [
        {
            "realm_id": "123",
            "bill_id": "456",
            "vendor_name": "Acme LLC",
            "amount": 99.5,
            "risk_percent": 91.2,
            "alert_email": "owner@example.com",
            "email_sent": True,
            "email_error": None,
            "created_at": time.time(),
        }
    ]
    # Patch the store so no DB/JSON backend is touched; app.py calls
    # token_store.get_fraud_alerts through the module reference.
    monkeypatch.setattr(
        token_store, "get_fraud_alerts", AsyncMock(return_value=fake_alerts)
    )
    resp = client.get(
        "/alerts", headers={"X-API-Key": "test-key-123"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["alerts"][0]["vendor_name"] == "Acme LLC"


# --------------------------------------------------------------------------
# Webhook dedup + TTL
# --------------------------------------------------------------------------

def test_dedup_blocks_second_call_but_not_first():
    assert app_module._is_duplicate_webhook_event("realm:Create:1") is False
    assert app_module._is_duplicate_webhook_event("realm:Create:1") is True


def test_dedup_keys_are_independent():
    assert app_module._is_duplicate_webhook_event("realm:Create:1") is False
    assert app_module._is_duplicate_webhook_event("realm:Create:2") is False
    assert app_module._is_duplicate_webhook_event("realm:Update:1") is False


def test_dedup_ttl_expires_old_entries(monkeypatch):
    """An entry older than WEBHOOK_DEDUP_TTL_SECONDS must count as fresh
    again (Intuit's retry after the TTL window re-scores) and be purged."""
    monkeypatch.setattr(app_module, "WEBHOOK_DEDUP_TTL_SECONDS", 600)
    key = "realm:Create:1"
    # Simulate an entry recorded 601s ago.
    app_module._recent_webhook_events[key] = (
        time.monotonic() - app_module.WEBHOOK_DEDUP_TTL_SECONDS - 1
    )
    assert app_module._is_duplicate_webhook_event(key) is False  # expired -> fresh
    # The expired entry was replaced with a fresh one (re-recorded as
    # seen now), not left with its stale timestamp.
    assert app_module._recent_webhook_events[key] > time.monotonic() - 1
    # ...and the immediate retry is correctly treated as a duplicate.
    assert app_module._is_duplicate_webhook_event(key) is True


def _signed_webhook_body(token: str) -> tuple[bytes, dict]:
    """Builds a webhook payload with a valid intuit-signature header."""
    payload = (
        b'{"eventNotifications": [{"realmId": "9", "dataChangeEvent": '
        b'{"entities": [{"name": "Bill", "id": "77", "operation": "Create"}]}}]}'
    )
    digest = hmac.new(token.encode(), payload, hashlib.sha256).digest()
    headers = {"intuit-signature": base64.b64encode(digest).decode()}
    return payload, headers


def test_webhook_end_to_end_dedups_retries(monkeypatch):
    """Full path: two identical signed webhook deliveries must enqueue
    scoring exactly once (Intuit's delivery is at-least-once)."""
    token = "test-verifier-token"
    monkeypatch.setattr(app_module, "INTUIT_VERIFIER_TOKEN", token)
    calls = []
    monkeypatch.setattr(
        app_module, "process_bill_event",
        lambda realm_id, bill_id: calls.append((realm_id, bill_id)),
    )

    payload, headers = _signed_webhook_body(token)
    for _ in range(2):
        resp = client.post("/webhooks/quickbooks", content=payload, headers=headers)
        assert resp.status_code == 200

    assert calls == [("9", "77")]


def test_webhook_rejects_unsigned_when_token_set(monkeypatch):
    monkeypatch.setattr(app_module, "INTUIT_VERIFIER_TOKEN", "test-verifier-token")
    resp = client.post("/webhooks/quickbooks", content=b"{}", headers={})
    assert resp.status_code == 401
