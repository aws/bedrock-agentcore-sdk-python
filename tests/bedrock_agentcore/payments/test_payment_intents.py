"""Payment intent wrapper behavior independent of generated model availability."""

import copy
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from bedrock_agentcore.payments import PaymentError, PaymentManager

ARN = "arn:aws:bedrock-agentcore:us-west-2:123456789012:payment-manager/shop-1234567890"
CHECKOUT = {
    "merchant": {"name": "Shop", "website": "https://shop.example"},
    "lineItems": [{"sku": "item", "quantity": 2, "amount": {"value": "5.00", "currency": "EUR"}}],
    "totalAmount": {"value": "11.00", "currency": "EUR"},
    "amountBreakdown": {"shipping": {"value": "1.00", "currency": "EUR"}},
    "amountMode": "EXACT",
    "returnUrl": "https://shop.example/return",
    "referenceId": "order-1",
}


@pytest.fixture
def manager():
    with patch("bedrock_agentcore.payments.manager.boto3.Session"):
        yield PaymentManager(ARN, region_name="us-west-2", agent_name="shop")


CALLS = [
    (
        "create_payment_intent",
        {"payment_connector_id": "pc-1", "capture_strategy": "FUTURE", "checkout_details": CHECKOUT},
        {"paymentConnectorId": "pc-1", "captureStrategy": "FUTURE", "checkoutDetails": CHECKOUT},
        True,
    ),
    ("get_payment_intent", {}, {}, True),
    (
        "create_buyer_approval_url",
        {"parent_origin": "https://shop.example"},
        {"parentOrigin": "https://shop.example"},
        False,
    ),
    ("initiate_payment_intent", {}, {}, False),
    (
        "authorize_payment_intent",
        {"partner_callback_result": "sensitive-callback"},
        {"partnerCallbackResult": "sensitive-callback"},
        False,
    ),
    (
        "capture_payment_intent",
        {"capture_amount": {"value": "1.00", "currency": "EUR"}},
        {"captureAmount": {"value": "1.00", "currency": "EUR"}},
        False,
    ),
    ("cancel_payment_intent", {}, {}, True),
]


@pytest.mark.parametrize("name,kwargs,wire,unwrap", CALLS)
@pytest.mark.parametrize("auth", ["iam", "bearer", "provider"])
def test_intent_requests_identity_and_responses(manager, name, kwargs, wire, unwrap, auth):
    kwargs = copy.deepcopy(kwargs)
    wire = copy.deepcopy(wire)
    if auth == "bearer":
        manager._bearer_token = "jwt"
    elif auth == "provider":
        manager._token_provider = lambda: "jwt"
    if name != "create_payment_intent":
        kwargs["payment_intent_id"] = "pi-1"
        wire["paymentIntentId"] = "pi-1"
    if name != "get_payment_intent":
        kwargs["client_token"] = "caller-owned-token"
        wire["clientToken"] = "caller-owned-token"
    wire["paymentManagerArn"] = ARN
    if auth == "iam":
        wire["userId"] = "buyer"
    response = {
        "paymentIntent": {"status": "REAUTH_REQUIRED", "checkoutDetails": copy.deepcopy(CHECKOUT)},
        "capture": {"status": "CAPTURE_PENDING"},
        "partnerIntentData": {"nested": [{"boolean": True, "count": 1, "null": None}]},
        "buyerApprovalUrl": "https://approval.example/sensitive",
        "paymentIntentVersion": 2,
        "expiresAt": "expiry",
    }
    getattr(manager._payment_client, name).return_value = response
    result = getattr(manager, name)(**kwargs, user_id=" buyer ")
    assert result is (response["paymentIntent"] if unwrap else response)
    getattr(manager._payment_client, name).assert_called_once_with(**wire)
    assert CHECKOUT["lineItems"][0]["amount"]["value"] == "5.00"


@pytest.mark.parametrize("token", [None, "", "  ", 123, False])
def test_capture_requires_caller_token_before_call(manager, token):
    with pytest.raises(ValueError, match="caller-owned"):
        manager.capture_payment_intent("pi-1", client_token=token)
    manager._payment_client.capture_payment_intent.assert_not_called()


def test_capture_token_is_keyword_only_and_required(manager):
    with pytest.raises(TypeError):
        manager.capture_payment_intent("pi-1")
    with pytest.raises(TypeError):
        manager.capture_payment_intent("pi-1", "token")


@pytest.mark.parametrize("status", ["PAYMENT_DECLINED", "REAUTH_REQUIRED", "INITIATED"])
def test_authorization_preserves_nonterminal_and_decline_statuses(manager, status):
    expected = {"paymentIntent": {"status": status}, "capture": {"status": "CAPTURE_PENDING"}}
    manager._payment_client.authorize_payment_intent.return_value = expected
    assert manager.authorize_payment_intent("pi-1") == expected


@pytest.mark.parametrize("code", ["AccessDeniedException", "ResourceNotFoundException", "ValidationException"])
def test_safe_error_preserves_code_request_id_without_sensitive_content(manager, code, caplog):
    manager._payment_client.authorize_payment_intent.side_effect = ClientError(
        {"Error": {"Code": code, "Message": "sensitive-callback"}, "ResponseMetadata": {"RequestId": "request-123"}},
        "AuthorizePaymentIntent",
    )
    with pytest.raises(PaymentError) as exc:
        manager.authorize_payment_intent("pi-1", partner_callback_result="sensitive-callback")
    assert exc.value.code == code
    assert exc.value.request_id == "request-123"
    assert "sensitive-callback" not in str(exc.value) + caplog.text
    assert exc.value.__suppress_context__


def test_capture_application_retry_preserves_exact_token(manager):
    manager._payment_client.capture_payment_intent.return_value = {"capture": {"status": "CAPTURE_PENDING"}}
    for _ in range(2):
        manager.capture_payment_intent("pi-1", client_token="persisted-token")
    assert [call.kwargs["clientToken"] for call in manager._payment_client.capture_payment_intent.call_args_list] == [
        "persisted-token",
        "persisted-token",
    ]


def test_mutation_generates_one_token_when_unspecified(manager):
    manager._payment_client.cancel_payment_intent.return_value = {"paymentIntent": {"status": "CANCELLED"}}
    with patch("bedrock_agentcore.payments.manager.uuid.uuid4", return_value="generated") as token:
        manager.cancel_payment_intent("pi-1")
    token.assert_called_once()
    assert manager._payment_client.cancel_payment_intent.call_args.kwargs["clientToken"] == "generated"


def test_token_refresh_failure_does_not_echo_secret(manager):
    original = RuntimeError("private-token")
    manager._token_provider = MagicMock(side_effect=original)
    with pytest.raises(PaymentError) as exc:
        manager._inject_bearer_token(MagicMock())
    assert "private-token" not in str(exc.value)
    assert exc.value.__cause__ is original


def test_payment_error_keeps_exception_constructor_compatibility():
    assert PaymentError().args == ()
    assert PaymentError("one", "two").args == ("one", "two")
