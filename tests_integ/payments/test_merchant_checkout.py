"""Opt-in sandbox checkout checks; no live calls without explicit fixture inputs."""

import os
import uuid

import pytest

from bedrock_agentcore.payments import PaymentError, PaymentManager

REQUIRED = (
    "PAYMENTS_CHECKOUT_MANAGER_ARN",
    "PAYMENTS_CHECKOUT_CONNECTOR_ID",
    "PAYMENTS_CHECKOUT_BUYER_ID",
    "PAYMENTS_CHECKOUT_OTHER_BUYER_ID",
    "PAYMENTS_CHECKOUT_REGION",
)
pytestmark = pytest.mark.skipif(
    os.getenv("PAYMENTS_CHECKOUT_SANDBOX") != "1" or any(not os.getenv(key) for key in REQUIRED),
    reason="Requires explicit PAYMENTS_CHECKOUT_SANDBOX=1 and sandbox checkout fixture variables",
)


@pytest.mark.parametrize("currency", ["USD", "EUR"])
def test_checkout_create_read_ownership_early_initiate_and_cancel(currency):
    manager = PaymentManager(
        os.environ["PAYMENTS_CHECKOUT_MANAGER_ARN"], region_name=os.environ["PAYMENTS_CHECKOUT_REGION"]
    )
    buyer_id = os.environ["PAYMENTS_CHECKOUT_BUYER_ID"]
    intent = manager.create_payment_intent(
        os.environ["PAYMENTS_CHECKOUT_CONNECTOR_ID"],
        "FUTURE",
        {"merchant": {"name": "SDK sandbox checkout"}, "totalAmount": {"value": "1.00", "currency": currency}},
        user_id=buyer_id,
        client_token=str(uuid.uuid4()),
    )
    intent_id = intent["paymentIntentId"]
    try:
        current = manager.get_payment_intent(intent_id, user_id=buyer_id)
        assert current["checkoutDetails"]["totalAmount"] == {"value": "1.00", "currency": currency}
        with pytest.raises(PaymentError) as denied:
            manager.get_payment_intent(intent_id, user_id=os.environ["PAYMENTS_CHECKOUT_OTHER_BUYER_ID"])
        assert denied.value.code in ("AccessDeniedException", "ResourceNotFoundException")
        with pytest.raises(PaymentError) as early:
            manager.initiate_payment_intent(intent_id, user_id=buyer_id, client_token=str(uuid.uuid4()))
        assert early.value.code in ("ValidationException", "ConflictException", "AccessDeniedException")
    finally:
        cancelled = manager.cancel_payment_intent(intent_id, user_id=buyer_id, client_token=str(uuid.uuid4()))
        assert cancelled["status"] == "CANCELLED"
