"""SMS delivery for paid subscribers. Twilio if TWILIO_* creds set, else Sinch if SINCH_* set, else no-op.

- active_subscriber_phones(stripe_key): GET /v1/subscriptions?status=active, expand customer, return phones.
- bulk_send(phones, message): chunk into Twilio Bulk Messaging (10k/request) or Sinch batch.

Compliance: only call for transactional delivery to opted-in buyers; STOP handled by provider webhooks.
"""
import os
import urllib.request
import urllib.parse
import json
import base64


def _twilio_cfg():
    sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
    tok = os.environ.get("TWILIO_AUTH_TOKEN", "")
    frm = os.environ.get("TWILIO_FROM", "")  # Messaging Service SID or number
    return (sid, tok, frm) if sid and tok and frm else None


def _sinch_cfg():
    key = os.environ.get("SINCH_API_KEY", "")
    secret = os.environ.get("SINCH_API_SECRET", "")
    frm = os.environ.get("SINCH_FROM", "")
    return (key, secret, frm) if key and secret and frm else None


def active_subscriber_phones(stripe_key: str) -> list[str]:
    """All phone numbers of customers with an active Stripe subscription (customer.phone collected at checkout)."""
    phones = []
    url = "https://api.stripe.com/v1/subscriptions?status=active&limit=100&expand[]=data.customer"
    while url:
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {stripe_key}",
            "User-Agent": "statscout/1.0",
        })
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode())
        for sub in d.get("data", []):
            cust = sub.get("customer")
            if isinstance(cust, dict):
                ph = cust.get("phone")
                if ph:
                    phones.append(ph)
        if d.get("has_more"):
            url = f"https://api.stripe.com/v1/subscriptions?status=active&limit=100&starting_after={d['data'][-1]['id']}&expand[]=data.customer"
        else:
            url = None
    return phones


def bulk_send(phones: list[str], message: str) -> int:
    """Send one message to all phones via Twilio Bulk Messaging (10k/request) or Sinch batch. Returns count sent."""
    if not phones:
        return 0
    tw = _twilio_cfg()
    if tw:
        sid, tok, frm = tw
        sent = 0
        for i in range(0, len(phones), 10000):
            chunk = phones[i:i + 10000]
            body = urllib.parse.urlencode({"To": json.dumps(chunk), "From": frm, "Body": message[:1600]}).encode()
            req = urllib.request.Request(
                "https://messaging.twilio.com/v1/BulkMessages",
                data=body,
                headers={"Authorization": "Basic " + base64.b64encode(f"{sid}:{tok}".encode()).decode(),
                         "Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                json.loads(r.read().decode())
            sent += len(chunk)
        return sent
    si = _sinch_cfg()
    if si:
        key, secret, frm = si
        auth = base64.b64encode(f"{key}:{secret}".encode()).decode()
        body = json.dumps({"from": frm, "to": phones, "body": message[:1600]}).encode()
        req = urllib.request.Request(
            "https://sms.api.sinch.com/xms/v1/batches",
            data=body,
            headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            json.loads(r.read().decode())
        return len(phones)
    return 0  # no SMS provider configured
