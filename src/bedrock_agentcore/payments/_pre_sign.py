"""Run ``pre_sign_policy`` on the payment option selected for signing.

A 402 response can carry payment options in several places: MPP ``WWW-Authenticate``
challenges, the x402 v2 ``Payment-Required`` header, and the x402 body. The manager selects
exactly one, then the policy runs on a view of the 402 that contains only that option.
"""

import base64
import copy
import json
from typing import Any, Dict, Optional

from ._validation import PreSignPolicyRejected, apply_pre_sign_policy
from .mpp import challenge_network, decode_challenge_request

_PAYMENT_REQUIRED = "payment-required"
_WWW_AUTHENTICATE = "www-authenticate"

LOCATION_MPP = "www-authenticate"
LOCATION_X402_HEADER = "payment-required"
LOCATION_X402_BODY = "body"


def _headers(request: Dict[str, Any]) -> Dict[str, Any]:
    headers = request.get("headers")
    return headers if isinstance(headers, dict) else {}


def build_policy_view(
    request: Dict[str, Any],
    location: str,
    selected: Dict[str, Any],
    normalized: Dict[str, Any],
) -> Dict[str, Any]:
    """Return a copy of the 402 that carries only the selected option, where it came from.

    Every other payment location is removed. A removed body is ``None`` rather than ``{}``
    so a policy that iterates ``body["accepts"]`` raises instead of seeing an empty list.
    """
    headers = {
        k: v
        for k, v in _headers(request).items()
        if not (isinstance(k, str) and k.lower() in (_PAYMENT_REQUIRED, _WWW_AUTHENTICATE))
    }
    body: Any = None
    payload: Dict[str, Any]

    if location == LOCATION_MPP:
        headers["WWW-Authenticate"] = selected["raw"]
    elif location == LOCATION_X402_HEADER:
        header_key, raw = next(
            (k, v) for k, v in _headers(request).items() if isinstance(k, str) and k.lower() == _PAYMENT_REQUIRED
        )
        payload = json.loads(base64.b64decode(raw))
        payload["accepts"] = [copy.deepcopy(selected)]
        headers[header_key] = base64.b64encode(json.dumps(payload).encode()).decode()
    elif location == LOCATION_X402_BODY:
        raw_body = request.get("body")
        payload = json.loads(raw_body) if isinstance(raw_body, str) else copy.deepcopy(raw_body or {})
        payload["accepts"] = [copy.deepcopy(selected)]
        body = json.dumps(payload) if isinstance(raw_body, str) else payload
    else:  # pragma: no cover - callers pass one of the constants above
        raise PreSignPolicyRejected(f"Unknown payment location '{location}'.")

    return {
        "statusCode": request.get("statusCode"),
        "headers": headers,
        "body": body,
        "selectedPaymentOption": normalized,
    }


def normalize_x402_option(selected: Dict[str, Any], location: str, version: int) -> Dict[str, Any]:
    """Flatten a selected x402 ``accepts`` entry into the fields a policy usually checks."""
    amount = selected.get("amount")
    if amount is None:
        amount = selected.get("maxAmountRequired")
    return {
        "protocol": "x402",
        "x402Version": version,
        "location": location,
        "payTo": selected.get("payTo"),
        "amount": amount,
        "asset": selected.get("asset"),
        "network": selected.get("network"),
        "scheme": selected.get("scheme"),
        "raw": copy.deepcopy(selected),
    }


def normalize_mpp_option(challenge: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a selected MPP challenge into the same fields as :func:`normalize_x402_option`."""
    decoded = decode_challenge_request(challenge)
    return {
        "protocol": "mpp",
        "location": LOCATION_MPP,
        "payTo": decoded.get("recipient"),
        "amount": decoded.get("amount"),
        "asset": decoded.get("currency"),
        "network": challenge_network(challenge),
        "scheme": challenge.get("intent"),
        "method": challenge.get("method"),
        "challengeId": challenge.get("id"),
        "raw": copy.deepcopy(decoded),
    }


def enforce_pre_sign_policy(
    policy: Optional[Any],
    request: Dict[str, Any],
    location: str,
    selected: Dict[str, Any],
    normalized: Dict[str, Any],
) -> None:
    """Run the policy on the selected option only. Fail-closed.

    No-op when ``policy`` is None, so integrators who never set a policy see no change.
    """
    if policy is None:
        return
    try:
        view = build_policy_view(request, location, selected, normalized)
    except Exception as exc:
        raise PreSignPolicyRejected(f"Could not isolate the selected payment option ({type(exc).__name__}).") from exc
    apply_pre_sign_policy(policy, view)
