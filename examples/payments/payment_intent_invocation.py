"""Run local payment intent tool wiring: python examples/payments/payment_intent_invocation.py.

Uses real Strands tools with an in-memory service double, no AWS calls,
model invocation, or browser. In production, authenticate the request first, load
the user's payment details and persisted tokens from application storage, and construct an
authorized PaymentManager. Never derive the authoritative user from JSON or an
unverified Runtime header. See merchant_checkout.py for separate backend actions.
"""

import argparse
import json
from typing import Any, Callable, Dict

from bedrock_agentcore.payments import (
    PaymentIntentTokens,
    PaymentIntentTools,
    PaymentInvocationContext,
    PaymentManager,
)


def build_intent_tools(
    payload: Dict[str, Any],
    *,
    authenticated_user_id: str,
    load_authorized_payment: Callable[[str], Dict[str, Any]],
    manager_factory: Callable[[], PaymentManager],
    deliver_approval: Callable[[Dict[str, Any]], None],
) -> PaymentIntentTools:
    """Fail identity checks before loading payment details, constructing a client, or delivering UI data.

    authenticated_user_id must be independently resolved by the application's
    authentication/authorization layer. load_authorized_payment must enforce this
    user's ownership and return trusted payment details, configuration, and durable tokens.
    deliver_approval must route to the same authenticated user's UI session.
    """
    context = PaymentInvocationContext.from_payload(payload, authenticated_user_id=authenticated_user_id)
    payment = load_authorized_payment(context.user_id)
    return PaymentIntentTools(
        manager_factory(),
        context,
        payment_connector_id=payment["connector_id"],
        capture_strategy=payment["capture_strategy"],
        checkout_details=payment["checkout_details"],
        parent_origin=payment["parent_origin"],
        tokens=PaymentIntentTokens(**payment["tokens"]),
        deliver_approval=deliver_approval,
    )


class _DemoManager:
    """Local service double; production uses PaymentManager with the configured application credentials."""

    def create_payment_intent(self, **kwargs):
        return {
            "paymentIntentId": "demo-intent",
            "status": "CREATED",
            "buyerApprovalStatus": "BUYER_APPROVAL_REQUIRED",
        }

    def get_payment_intent(self, **kwargs):
        return self.create_payment_intent()

    def create_buyer_approval_url(self, **kwargs):
        return {"paymentIntentId": "demo-intent", "buyerApprovalUrl": "https://example.invalid/user-only"}


def demo(framework: str) -> None:
    """Exercise actual framework tools with explicit application and UI boundaries."""
    if framework != "strands":
        raise ValueError("Only the Strands payment intent adapter is available")
    # Demo fixture standing in for a verified server-side login session. It is
    # intentionally independent of both the incoming body and Runtime headers.
    verified_application_user = "demo-user"
    payload = json.loads('{"prompt":"review this payment","user_id":"demo-user"}')
    ui_messages = []
    trusted_payment = {
        "connector_id": "demo-connector",
        "capture_strategy": "FUTURE",
        "checkout_details": {
            "totalAmount": {"value": "10.00", "currency": "EUR"},
            "merchant": {"name": "Demo application"},
        },
        "parent_origin": "https://application.example",
        # Production stores these before invoking tools, and reloads them on retry.
        "tokens": {"create": "demo-create", "approval": "demo-approval", "cancel": "demo-cancel"},
    }
    intent_tools = build_intent_tools(
        payload,
        authenticated_user_id=verified_application_user,
        load_authorized_payment=lambda user_id: trusted_payment,
        manager_factory=_DemoManager,
        deliver_approval=ui_messages.append,
    )
    from bedrock_agentcore.payments.integrations.strands import create_payment_intent_tools

    tools = create_payment_intent_tools(intent_tools)
    # Production: Agent(model=application_model, tools=tools). The application
    # supplies the prompt, excluding approval/partner data from model messages.
    by_name = {tool.tool_name: tool for tool in tools}
    created = by_name["create_payment_intent"]()
    delivered = by_name["create_buyer_approval_url"]()
    # Only safe summaries reach the agent/operator. The app transports ui_messages
    # to the authenticated user UI; that UI approves and contacts the PSP.
    print(json.dumps({"created": created, "delivery": delivered}))
    assert len(ui_messages) == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=["strands"], default="strands")
    demo(parser.parse_args().framework)
