"""Role-separated checkout building blocks for an application's backend and UI.

Configure two PaymentManager instances with different IAM sessions. These are
application-owned functions, not agent tools: their buyer, checkout and token
arguments must come from trusted application state, and create_checkout returns
sensitive approval data for UI delivery only. Do not register these functions
directly with an agent or return their UI data in model messages or logs.
Use the bound PaymentIntentTools tool factories in payment_intent_invocation.py for
agent registration. The UI owns buyer approval and PSP browser interaction;
these functions never open a browser or redeem an approval link.
"""

from typing import Any, Dict

from bedrock_agentcore.payments import PaymentManager


def create_checkout(
    agent: PaymentManager,
    *,
    buyer_id: str,
    connector_id: str,
    trusted_checkout: Dict[str, Any],
    parent_origin: str,
    create_token: str,
    approval_token: str,
) -> Dict[str, Any]:
    """Create from trusted catalog data and return a UI-only approval response."""
    intent = agent.create_payment_intent(
        connector_id,
        "FUTURE",
        trusted_checkout,
        user_id=buyer_id,
        client_token=create_token,
    )
    return agent.create_buyer_approval_url(
        intent["paymentIntentId"],
        parent_origin,
        user_id=buyer_id,
        client_token=approval_token,
    )


def start_provider_checkout(
    backend: PaymentManager, *, buyer_id: str, intent_id: str, initiate_token: str
) -> Dict[str, Any]:
    """After UI approval, start the provider session and return sensitive UI data."""
    intent = backend.get_payment_intent(intent_id, user_id=buyer_id)
    if intent["buyerApprovalStatus"] != "BUYER_APPROVAL_CONFIRMED":
        raise ValueError("Buyer approval is not confirmed")
    return backend.initiate_payment_intent(intent_id, user_id=buyer_id, client_token=initiate_token)


def authorize_checkout(
    backend: PaymentManager,
    *,
    buyer_id: str,
    intent_id: str,
    authorize_token: str,
    partner_callback_result: str | None = None,
) -> Dict[str, Any]:
    """After PSP browser interaction, authorize without assuming settlement."""
    return backend.authorize_payment_intent(
        intent_id,
        partner_callback_result=partner_callback_result,
        user_id=buyer_id,
        client_token=authorize_token,
    )


def capture_for_fulfillment(
    backend: PaymentManager, *, buyer_id: str, intent_id: str, persisted_capture_token: str
) -> bool:
    """Reuse the persisted token on retries; fulfill only a confirmed full capture."""
    result = backend.capture_payment_intent(intent_id, user_id=buyer_id, client_token=persisted_capture_token)
    return result["capture"]["status"] == "CAPTURED" and result["paymentIntent"]["status"] == "CAPTURED"


def cancel_checkout(agent: PaymentManager, *, buyer_id: str, intent_id: str, cancel_token: str) -> Dict[str, Any]:
    """An agent can request cancellation; the service enforces terminal conflicts."""
    return agent.cancel_payment_intent(intent_id, user_id=buyer_id, client_token=cancel_token)
