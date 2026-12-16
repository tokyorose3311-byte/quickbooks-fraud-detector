"""
QuickBooks data fetcher & email alert sender.

Fetches a Bill and its Vendor from QuickBooks Online, builds the
feature set the fraud model expects, and can send an email alert
over SMTP (works with Gmail, SendGrid, Amazon SES, etc. — anything
that speaks SMTP).
"""
import difflib
import logging
import os
import re
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage

import httpx

logger = logging.getLogger("b2b-fraud-detector")


def _log_intuit_tid(response: httpx.Response, call_label: str) -> None:
    """Captures the intuit_tid response header on every QuickBooks API call.

    Intuit recommends logging this value: it's the unique ID their support
    team uses to trace a specific request server-side when troubleshooting,
    so we record it alongside the endpoint it came from."""
    tid = response.headers.get("intuit_tid")
    if tid:
        logger.info("intuit_tid=%s call=%s status=%s", tid, call_label, response.status_code)

# --- QuickBooks API configuration ------------------------------------
# QBO_ENVIRONMENT controls which QuickBooks host is used. Keep this as
# "sandbox" until you are ready to go live.
QBO_ENVIRONMENT = os.getenv("QBO_ENVIRONMENT", "sandbox")
QBO_BASE_URL = (
    "https://sandbox-quickbooks.api.intuit.com/v3/company"
    if QBO_ENVIRONMENT == "sandbox"
    else "https://quickbooks.api.intuit.com/v3/company"
)

# --- Email alert configuration (set these as environment variables) --
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")

_VALID_QBO_ID = re.compile(r"^[A-Za-z0-9\-]+$")


def _safe_qbo_id(value: str, field_name: str) -> str:
    """QuickBooks IDs are short alphanumeric tokens. Reject anything
    else before it's dropped into a query string, so a malformed or
    tampered-with ID can't be used to inject extra query clauses."""
    if not value or not _VALID_QBO_ID.match(value):
        raise ValueError(f"Unexpected {field_name} from QuickBooks: {value!r}")
    return value


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Vendor names this similar to another existing vendor are treated as a
# likely look-alike (e.g. "Norton Lumber Co" vs "Norton Lumber Co, LLC").
# Kept high/conservative on purpose: this should catch near-duplicates,
# not merely-related vendor names that share a common word.
_LOOKALIKE_NAME_THRESHOLD = 0.90

# Common legal-entity suffixes and punctuation are stripped before
# comparing vendor names. Without this, "Norton Lumber Co" vs. "Norton
# Lumber Co, LLC" — the single most common look-alike-vendor pattern —
# scores well below any sane raw similarity threshold and would be missed.
_NAME_SUFFIX_RE = re.compile(
    r"\b(llc|inc|incorporated|co|corp|corporation|ltd|limited|group|company|the)\b"
)
_NAME_PUNCT_RE = re.compile(r"[^a-z0-9\s]")


def _normalize_vendor_name(name: str) -> str:
    n = _NAME_PUNCT_RE.sub(" ", name.lower())
    n = _NAME_SUFFIX_RE.sub(" ", n)
    return re.sub(r"\s+", " ", n).strip()


def _check_vendor_identity_flags(vendor: dict) -> list:
    """Rule-based vendor data-quality checks, independent of the ML risk
    score. Any flag returned here is treated as an automatic "alert
    regardless of AI score" signal — these catch missing/malformed vendor
    contact info, which the model itself was never trained to look at."""
    flags = []

    email = ((vendor.get("PrimaryEmailAddr") or {}).get("Address") or "").strip()
    if not email:
        flags.append("Vendor has no email address on file")
    elif not _EMAIL_RE.match(email):
        flags.append(f"Vendor email address looks malformed: {email!r}")

    phone = ((vendor.get("PrimaryPhone") or {}).get("FreeFormNumber") or "").strip()
    digits_only = re.sub(r"\D", "", phone)
    if not phone:
        flags.append("Vendor has no phone number on file")
    elif len(digits_only) < 7:
        flags.append(f"Vendor phone number looks incomplete: {phone!r}")

    addr = vendor.get("BillAddr") or {}
    if not addr.get("Line1") or not addr.get("City"):
        flags.append("Vendor has no complete billing address on file")

    return flags


async def _check_lookalike_vendor_name(
    client: httpx.AsyncClient, base_url: str, realm_id: str, headers: dict,
    vendor_id: str, vendor_name: str,
) -> list:
    """Flags when this vendor's name is suspiciously close to another
    vendor already in the same QuickBooks company — the classic
    look-alike-vendor trick used to redirect payments."""
    flags = []
    try:
        res = await client.get(
            f"{base_url}/{realm_id}/query",
            params={"query": "SELECT Id, DisplayName FROM Vendor MAXRESULTS 1000"},
            headers=headers,
        )
        _log_intuit_tid(res, "query_all_vendors")
        res.raise_for_status()
        other_vendors = res.json().get("QueryResponse", {}).get("Vendor", [])
    except Exception:
        logger.exception("Could not fetch vendor list for look-alike-name check; skipping.")
        return flags

    normalized_self = _normalize_vendor_name(vendor_name)
    for other in other_vendors:
        other_id = other.get("Id")
        other_name = (other.get("DisplayName") or "").strip()
        if not other_name or other_id == vendor_id:
            continue
        normalized_other = _normalize_vendor_name(other_name)
        if not normalized_other or normalized_other == normalized_self:
            # Same name once suffixes/punctuation are stripped (e.g. "Norton
            # Lumber Co" vs. "Norton Lumber Co, LLC") but a different vendor
            # record — the single most common look-alike-vendor pattern.
            flags.append(
                f"Vendor name '{vendor_name}' matches existing vendor '{other_name}' "
                f"once punctuation/LLC-type suffixes are ignored — verify this isn't "
                f"a duplicate or look-alike vendor"
            )
            continue
        ratio = difflib.SequenceMatcher(None, normalized_self, normalized_other).ratio()
        if ratio >= _LOOKALIKE_NAME_THRESHOLD:
            flags.append(
                f"Vendor name '{vendor_name}' is very similar to existing vendor "
                f"'{other_name}' ({ratio:.0%} match) — verify this isn't a look-alike"
            )

    return flags


async def fetch_and_extract_features(realm_id: str, bill_id: str, access_token: str) -> dict:
    """Fetches Bill & Vendor details from QuickBooks and builds the ML model's features."""
    realm_id = _safe_qbo_id(realm_id, "realm_id")
    bill_id = _safe_qbo_id(bill_id, "bill_id")

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        # 1. Fetch the new or updated Bill
        bill_res = await client.get(f"{QBO_BASE_URL}/{realm_id}/bill/{bill_id}", headers=headers)
        _log_intuit_tid(bill_res, "get_bill")
        bill_res.raise_for_status()
        bill = bill_res.json().get("Bill", {})

        total_amt = float(bill.get("TotalAmt", 0))
        vendor_id = _safe_qbo_id(bill.get("VendorRef", {}).get("value", ""), "vendor_id")
        vendor_name = bill.get("VendorRef", {}).get("name", "Unknown Vendor")
        create_time_str = bill.get("MetaData", {}).get("CreateTime")

        # 2. Fetch the Vendor's profile
        vendor_res = await client.get(f"{QBO_BASE_URL}/{realm_id}/vendor/{vendor_id}", headers=headers)
        _log_intuit_tid(vendor_res, "get_vendor")
        vendor_res.raise_for_status()
        vendor = vendor_res.json().get("Vendor", {})

        # 3. Query historical Bills for this Vendor to calculate average invoice size.
        # vendor_id is validated above, so it's safe to interpolate into the QBO query.
        query = f"SELECT TotalAmt, Id FROM Bill WHERE VendorRef = '{vendor_id}'"
        hist_res = await client.get(
            f"{QBO_BASE_URL}/{realm_id}/query",
            params={"query": query},
            headers=headers,
        )
        _log_intuit_tid(hist_res, "query_vendor_bills")
        hist_res.raise_for_status()
        past_bills = hist_res.json().get("QueryResponse", {}).get("Bill", [])
        past_amounts = [float(b["TotalAmt"]) for b in past_bills if b.get("Id") != bill_id]

        vendor_avg = (sum(past_amounts) / len(past_amounts)) if past_amounts else total_amt
        amount_vs_vendor_avg = round(total_amt / vendor_avg, 2) if vendor_avg > 0 else 1.0

        # 4. Calculate vendor age & recent profile/bank changes
        now = datetime.now(timezone.utc)
        vendor_meta = vendor.get("MetaData", {})
        v_created_str = vendor_meta.get("CreateTime")
        v_updated_str = vendor_meta.get("LastUpdatedTime")

        if v_created_str and v_updated_str:
            v_created = datetime.fromisoformat(v_created_str.replace("Z", "+00:00"))
            v_updated = datetime.fromisoformat(v_updated_str.replace("Z", "+00:00"))
            vendor_age_days = max(1, (now - v_created).days)
            days_since_vendor_edit = (now - v_updated).days
            # Flag if vendor details/bank account were modified within the last 14 days
            bank_account_changed = 1 if (days_since_vendor_edit <= 14 and vendor_age_days > 14) else 0
        else:
            # QuickBooks always returns MetaData for a Vendor; this is a defensive
            # fallback in case the API response is ever malformed.
            vendor_age_days = 1
            bank_account_changed = 0

        # 5. Check if Bill was created on a weekend or outside business hours (8 AM - 6 PM UTC)
        if create_time_str:
            b_created = datetime.fromisoformat(create_time_str.replace("Z", "+00:00"))
            is_weekend_or_night = 1 if (b_created.weekday() >= 5 or b_created.hour < 8 or b_created.hour > 18) else 0
        else:
            is_weekend_or_night = 0

        # 6. Rule-based vendor identity checks — independent of the ML
        # score. These catch missing/malformed vendor contact info and
        # look-alike vendor names, which the model isn't trained to see.
        identity_flags = _check_vendor_identity_flags(vendor)
        identity_flags += await _check_lookalike_vendor_name(
            client, QBO_BASE_URL, realm_id, headers, vendor_id, vendor_name,
        )

        return {
            "vendor_name": vendor_name,
            "total_amt": total_amt,
            "identity_flags": identity_flags,
            "features": {
                "amount_vs_vendor_avg": amount_vs_vendor_avg,
                "bank_account_changed": bank_account_changed,
                "vendor_age_days": vendor_age_days,
                "is_weekend_or_night": is_weekend_or_night,
                "email_domain_mismatch": 0,  # TODO: expand with email header scanning
            },
        }


def send_fraud_alert(
    owner_email: str, vendor_name: str, amount: float, risk_percent: float,
    identity_flags: list = None,
):
    """Sends an immediate warning email when a high-risk QuickBooks bill is
    flagged by the AI score, by a vendor-identity rule flag, or both."""
    if not SMTP_USER or not SMTP_PASS:
        raise RuntimeError(
            "SMTP_USER and SMTP_PASS must be set (as environment variables) before "
            "send_fraud_alert can send mail."
        )
    identity_flags = identity_flags or []

    msg = EmailMessage()
    msg["Subject"] = f"URGENT: High Fraud Risk ({risk_percent}%) on {vendor_name} Bill"
    msg["From"] = SMTP_USER
    msg["To"] = owner_email

    body = (
        f"Your QuickBooks Fraud Watchdog flagged an incoming bill for review:\n\n"
        f"- Vendor: {vendor_name}\n"
        f"- Amount: ${amount:,.2f}\n"
        f"- Fraud Risk Score: {risk_percent}%\n"
    )

    if identity_flags:
        body += "\nVendor identity issues detected:\n"
        for flag in identity_flags:
            body += f"- {flag}\n"

    body += (
        f"\nRecommended Action: HOLD PAYMENT and call the vendor using a known, "
        f"trusted phone number before releasing funds.\n\n"
        f"Questions about this alert or your BillHawk AI connection? "
        f"Contact support@billhawkai.store."
    )
    msg.set_content(body)

    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=15) as server:
        server.starttls()
        server.login(SMTP_USER, SMTP_PASS)
        server.send_message(msg)
