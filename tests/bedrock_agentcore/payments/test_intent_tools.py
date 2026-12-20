"""Bound payment intent operations, safe model outputs and UI-only approval delivery."""

import functools
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from bedrock_agentcore.payments import (
    PaymentError,
    PaymentIntentTokens,
    PaymentIntentTools,
    PaymentInvocationContext,
)

SECRET = "sensitive-partner-approval-value"
TOKENS = PaymentIntentTokens("persisted-create", "persisted-approval", "persisted-cancel")


def make_intent_tools(buyer="buyer-a", intent_id=None, manager=None, deliver=None):
    manager = manager or Mock()
    intent = {
        "paymentIntentId": f"intent-{buyer}",
        "status": "INITIATED",
        "buyerApprovalStatus": "BUYER_APPROVAL_CONFIRMED",
        "captureStrategy": "FUTURE",
        "partnerIntentData": {"token": SECRET},
        "checkoutDetails": {"secret": SECRET},
        "captures": [{"captureId": "capture-a", "status": "CAPTURE_PENDING", "partner": SECRET}],
        "buyerApprovalUrl": SECRET,
    }
    for method in ("create_payment_intent", "get_payment_intent", "cancel_payment_intent"):
        getattr(manager, method).return_value = intent
    manager.create_buyer_approval_url.return_value = {"paymentIntentId": f"intent-{buyer}", "url": SECRET}
    payload = {"user_id": buyer}
    if intent_id:
        payload["payment_intent_id"] = intent_id
    context = PaymentInvocationContext.from_payload(payload, authenticated_user_id=buyer)
    intent_tools = PaymentIntentTools(
        manager,
        context,
        payment_connector_id="trusted-connector",
        capture_strategy="FUTURE",
        checkout_details={"amount": {"value": "10.00", "currency": "EUR"}, "nested": {"cart": [1]}},
        parent_origin="https://application.example",
        tokens=TOKENS,
        deliver_approval=deliver,
    )
    return intent_tools, manager


def test_bound_methods_only_return_allowlisted_summary_and_ui_receives_secret(caplog):
    delivered = []
    intent_tools, manager = make_intent_tools(deliver=delivered.append)
    outputs = [
        intent_tools.create_payment_intent(),
        intent_tools.get_payment_intent(),
        intent_tools.create_buyer_approval_url(),
        intent_tools.cancel_payment_intent(),
    ]
    assert SECRET not in json.dumps(outputs) + caplog.text
    assert outputs[0]["status"] == "INITIATED"
    assert outputs[2] == {"paymentIntentId": "intent-buyer-a", "approvalUrlDelivered": True}
    assert delivered == [{"paymentIntentId": "intent-buyer-a", "url": SECRET}]
    assert set(outputs[1]) == {"paymentIntentId", "status", "buyerApprovalStatus", "captureStrategy", "captures"}
    assert outputs[1]["captures"] == [{"captureId": "capture-a", "status": "CAPTURE_PENDING"}]
    manager.initiate_payment_intent.assert_not_called()
    manager.authorize_payment_intent.assert_not_called()
    manager.capture_payment_intent.assert_not_called()
    for call in manager.method_calls:
        assert call.kwargs["user_id"] == "buyer-a"


def test_repeated_and_resumed_create_never_creates_second_intent():
    intent_tools, manager = make_intent_tools()
    with ThreadPoolExecutor(max_workers=4) as executor:
        outputs = list(executor.map(lambda _: intent_tools.create_payment_intent(), range(4)))
    assert {output["paymentIntentId"] for output in outputs} == {"intent-buyer-a"}
    manager.create_payment_intent.assert_called_once()
    assert manager.get_payment_intent.call_count == 3
    resumed, manager2 = make_intent_tools(intent_id="intent-buyer-a")
    resumed.create_payment_intent()
    manager2.create_payment_intent.assert_not_called()
    manager2.get_payment_intent.assert_called_once_with(user_id="buyer-a", payment_intent_id="intent-buyer-a")


def test_create_retry_reuses_token_and_trusted_nested_snapshot():
    intent_tools, manager = make_intent_tools()
    attempts = []

    def create(**kwargs):
        attempts.append(kwargs)
        kwargs["checkout_details"]["nested"]["cart"].append(2)
        if len(attempts) == 1:
            raise TimeoutError(SECRET)
        return {
            "paymentIntentId": "intent-buyer-a",
            "status": "CREATED",
            "buyerApprovalStatus": "BUYER_APPROVAL_REQUIRED",
        }

    manager.create_payment_intent.side_effect = create
    with pytest.raises(PaymentError):
        intent_tools.create_payment_intent()
    assert intent_tools.create_payment_intent()["status"] == "CREATED"
    assert [attempt["client_token"] for attempt in attempts] == ["persisted-create", "persisted-create"]
    assert attempts[1]["checkout_details"]["nested"]["cart"] == [1, 2]
    assert attempts[1]["checkout_details"]["amount"] == {"value": "10.00", "currency": "EUR"}


def test_constructor_copies_application_details():
    data = {"amount": {"value": "1.00", "currency": "USD"}}
    manager = Mock()
    manager.create_payment_intent.return_value = {
        "paymentIntentId": "i",
        "status": "CREATED",
        "buyerApprovalStatus": "BUYER_APPROVAL_REQUIRED",
    }
    intent_tools = PaymentIntentTools(
        manager,
        PaymentInvocationContext.from_payload({"user_id": "a"}, authenticated_user_id="a"),
        payment_connector_id="c",
        capture_strategy="INSTANT",
        checkout_details=data,
        parent_origin="https://example.test",
        tokens=TOKENS,
    )
    data["amount"]["value"] = "100.00"
    intent_tools.create_payment_intent()
    assert manager.create_payment_intent.call_args.kwargs["checkout_details"]["amount"]["value"] == "1.00"


@pytest.mark.parametrize("method", ["create_payment_intent", "get_payment_intent", "cancel_payment_intent"])
def test_service_errors_are_safe_for_model(method, caplog):
    intent_tools, manager = make_intent_tools(intent_id=None if method == "create_payment_intent" else "intent-buyer-a")
    getattr(manager, method).side_effect = RuntimeError(SECRET)
    with pytest.raises(PaymentError) as exc:
        getattr(intent_tools, method)()
    assert SECRET not in str(exc.value) + caplog.text
    assert exc.value.__suppress_context__


def test_ui_failure_is_redacted_and_approval_token_reused(caplog):
    sink = Mock(side_effect=[ValueError(SECRET), None])
    intent_tools, manager = make_intent_tools(intent_id="intent-buyer-a", deliver=sink)
    with pytest.raises(PaymentError) as exc:
        intent_tools.create_buyer_approval_url()
    assert SECRET not in str(exc.value) + caplog.text
    assert exc.value.__suppress_context__
    assert intent_tools.create_buyer_approval_url()["approvalUrlDelivered"]
    assert [call.kwargs["client_token"] for call in manager.create_buyer_approval_url.call_args_list] == [
        "persisted-approval",
        "persisted-approval",
    ]


@pytest.mark.parametrize("method", ["get_payment_intent", "cancel_payment_intent", "create_buyer_approval_url"])
def test_no_implicit_create_for_other_operations(method):
    intent_tools, manager = make_intent_tools(deliver=Mock())
    with pytest.raises(PaymentError, match="Create a payment intent"):
        getattr(intent_tools, method)()
    assert not manager.method_calls


def test_approval_requires_explicit_ui_channel_before_api_call():
    intent_tools, manager = make_intent_tools(intent_id="intent-buyer-a")
    with pytest.raises(PaymentError, match="UI delivery"):
        intent_tools.create_buyer_approval_url()
    manager.create_buyer_approval_url.assert_not_called()


@pytest.mark.parametrize("method", ["get_payment_intent", "cancel_payment_intent", "create_buyer_approval_url"])
def test_response_cannot_switch_bound_intent(method):
    sink = Mock()
    intent_tools, manager = make_intent_tools(intent_id="intent-buyer-a", deliver=sink)
    getattr(manager, method).return_value = {"paymentIntentId": "someone-else", "url": SECRET}
    with pytest.raises(PaymentError, match="bound intent"):
        getattr(intent_tools, method)()
    sink.assert_not_called()


@pytest.mark.parametrize("value", [None, "", " ", 3])
def test_caller_tokens_required(value):
    with pytest.raises(ValueError):
        PaymentIntentTokens(value, "approval", "cancel")


def test_async_callbacks_rejected_including_hidden_awaitable():
    async def sink(_):
        return None

    class AsyncSink:
        async def __call__(self, _):
            return None

    for callback in (sink, functools.partial(sink), AsyncSink(), "not-callable"):
        with pytest.raises(ValueError, match="synchronous"):
            make_intent_tools(deliver=callback)
    intent_tools, _ = make_intent_tools(intent_id="intent-buyer-a", deliver=lambda value: sink(value))
    with pytest.raises(PaymentError, match="Approval delivery failed"):
        intent_tools.create_buyer_approval_url()


def test_concurrent_buyers_use_separate_tools_context_and_ui():
    delivered_a, delivered_b = [], []
    first, manager_a = make_intent_tools(buyer="a", deliver=delivered_a.append)
    second, manager_b = make_intent_tools(buyer="b", deliver=delivered_b.append)

    def run(intent_tools):
        intent_tools.create_payment_intent()
        return intent_tools.create_buyer_approval_url()

    with ThreadPoolExecutor(max_workers=2) as executor:
        outputs = list(executor.map(run, [first, second]))
    assert [value["paymentIntentId"] for value in outputs] == ["intent-a", "intent-b"]
    assert delivered_a[0]["paymentIntentId"] == "intent-a"
    assert delivered_b[0]["paymentIntentId"] == "intent-b"
    assert manager_a.create_payment_intent.call_args.kwargs["user_id"] == "a"
    assert manager_b.create_payment_intent.call_args.kwargs["user_id"] == "b"


def test_legacy_context_cannot_be_used_for_payment_intent_tools():
    with pytest.raises(ValueError, match="Legacy"):
        PaymentIntentTools(
            Mock(),
            PaymentInvocationContext("a", payment_session_id="s"),
            payment_connector_id="c",
            capture_strategy="FUTURE",
            checkout_details={},
            parent_origin="https://example.test",
            tokens=TOKENS,
        )


@pytest.mark.parametrize("code", ["ConflictException", "ThrottlingException", "AccessDeniedException"])
def test_application_can_classify_intent_failures_without_exposing_service_message(code, caplog):
    intent_tools, manager = make_intent_tools()
    manager.create_payment_intent.side_effect = PaymentError(SECRET, code=code, request_id="request-123")
    with pytest.raises(PaymentError) as exc:
        intent_tools.create_payment_intent()
    assert exc.value.code == code
    assert exc.value.request_id == "request-123"
    assert SECRET not in str(exc.value) + caplog.text
    assert exc.value.__cause__ is None


def test_summary_preserves_required_fields_and_omits_absent_optional_fields():
    intent_tools, manager = make_intent_tools()
    intent = {
        "paymentIntentId": "intent-buyer-a",
        "status": "CREATED",
        "buyerApprovalStatus": "BUYER_APPROVAL_REQUIRED",
    }
    manager.create_payment_intent.return_value = intent
    assert intent_tools.create_payment_intent() == intent
