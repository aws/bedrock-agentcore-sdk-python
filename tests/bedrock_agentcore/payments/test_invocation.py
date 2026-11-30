"""CLI payload compatibility and independently authenticated buyer binding."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Lock
from unittest.mock import patch

import pytest

from bedrock_agentcore.payments import PaymentInvocationContext
from bedrock_agentcore.payments.integrations.config import AgentCorePaymentsConfig, AgentCorePaymentsPluginConfig
from bedrock_agentcore.payments.integrations.handlers import GenericPaymentHandler


@pytest.mark.parametrize(
    "wire,expected",
    [
        ('{"prompt":"checkout","user_id":"buyer-a"}', (None, None, None)),
        ('{"prompt":"resume","user_id":"buyer-a","payment_intent_id":"intent-a"}', ("intent-a", None, None)),
        (
            '{"prompt":"paid API","user_id":"buyer-a","payment_instrument_id":"instrument-a",'
            '"payment_session_id":"session-a"}',
            (None, "instrument-a", "session-a"),
        ),
    ],
)
def test_exact_cli_json_contract(wire, expected):
    payload = json.loads(wire)
    before = dict(payload)
    context = PaymentInvocationContext.from_payload(payload, authenticated_user_id="buyer-a")
    assert (context.payment_intent_id, context.payment_instrument_id, context.payment_session_id) == expected
    assert context.user_id == "buyer-a"
    assert payload == before
    with pytest.raises(FrozenInstanceError):
        context.user_id = "buyer-b"


@pytest.mark.parametrize("buyer", [None, "", " ", 3, False])
def test_independent_identity_is_required(buyer):
    with pytest.raises(ValueError, match="authenticated_user_id"):
        PaymentInvocationContext.from_payload({"user_id": "buyer-a"}, authenticated_user_id=buyer)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "buyer-a",
        {"user_id": None},
        {"user_id": ""},
        {"user_id": "buyer-b"},
        {"user_id": " buyer-a"},
        {"user_id": "buyer-a", "payment_intent_id": None},
        {"user_id": "buyer-a", "payment_intent_id": ""},
        {"user_id": "buyer-a", "payment_instrument_id": 3},
        {"user_id": "buyer-a", "payment_session_id": " "},
        {"user_id": "buyer-a", "payment_intent_id": "i", "payment_session_id": "s"},
        {"user_id": "buyer-a", "payment_intent_id": "i", "payment_instrument_id": "w"},
    ],
)
def test_invalid_or_conflicting_body_fails_safely(payload, caplog):
    with pytest.raises(ValueError) as exc:
        PaymentInvocationContext.from_payload(payload, authenticated_user_id="buyer-a")
    assert "buyer-a" not in str(exc.value) + caplog.text
    assert "buyer-b" not in str(exc.value) + caplog.text


def test_omitted_body_buyer_uses_authenticated_identity_and_ignores_runtime_fields():
    context = PaymentInvocationContext.from_payload(
        {"runtime_user_id": "another-buyer", "session_id": "runtime-session", "payment_session_id": "payment-session"},
        authenticated_user_id="buyer-a",
    )
    assert context.user_id == "buyer-a"
    assert context.payment_session_id == "payment-session"
    assert PaymentInvocationContext.from_payload({}, authenticated_user_id="buyer-a").user_id == "buyer-a"


@pytest.mark.parametrize("config_type", [AgentCorePaymentsPluginConfig, AgentCorePaymentsConfig])
def test_legacy_config_preserves_behavior_without_shared_state(config_type):
    handler = GenericPaymentHandler()
    handler.lock = Lock()
    handler.calls = []

    def audit(buyer):
        with handler.lock:
            handler.calls.append(buyer)

    template = config_type(
        payment_manager_arn="arn:aws:bedrock-agentcore:us-west-2:123456789012:payment-manager/test",
        payment_session_id="stale-session",
        payment_instrument_id="stale-instrument",
        payment_tool_allowlist=["paid_api"],
        network_preferences_config=["base"],
        custom_handlers={"custom": handler},
        bearer_token="test-bearer",
        auto_session=True,
        on_payment_error=audit,
    )

    def bind(buyer):
        context = PaymentInvocationContext.from_payload(
            {"user_id": buyer, "payment_instrument_id": f"instrument-{buyer}"},
            authenticated_user_id=buyer,
        )
        config = context.legacy_config(template)
        config.payment_session_id = f"new-session-{buyer}"
        config.payment_tool_allowlist.append(buyer)
        assert config.custom_handlers["custom"] is handler
        config.on_payment_error(buyer)
        config.custom_handlers[buyer] = handler
        return config

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = list(executor.map(bind, ["buyer-a", "buyer-b"]))
    assert first.user_id == "buyer-a"
    assert second.user_id == "buyer-b"
    assert first.payment_session_id == "new-session-buyer-a"
    assert second.payment_session_id == "new-session-buyer-b"
    assert template.user_id is None
    assert template.payment_session_id == "stale-session"
    assert template.payment_tool_allowlist == ["paid_api"]
    assert set(template.custom_handlers) == {"custom"}
    assert sorted(handler.calls) == ["buyer-a", "buyer-b"]
    assert first.custom_handlers is not second.custom_handlers
    assert first.on_payment_error is template.on_payment_error
    assert first.auto_session and second.auto_session
    assert first.network_preferences_config == ["base"]
    assert first.network_preferences_config is not template.network_preferences_config


def test_legacy_config_clears_omitted_ids_and_rejects_cross_buyer_template():
    context = PaymentInvocationContext.from_payload({"user_id": "a"}, authenticated_user_id="a")
    template = AgentCorePaymentsConfig(
        payment_manager_arn="arn:aws:bedrock-agentcore:us-west-2:123456789012:payment-manager/test",
        bearer_token="test-bearer",
        payment_instrument_id="old",
        payment_session_id="old",
    )
    copy = context.legacy_config(template)
    assert copy.payment_instrument_id is None and copy.payment_session_id is None
    template.user_id = "b"
    with pytest.raises(ValueError, match="Configured buyer"):
        context.legacy_config(template)
    with pytest.raises(TypeError):
        context.legacy_config({})


def test_intent_context_rejects_legacy_config():
    context = PaymentInvocationContext.from_payload(
        {"user_id": "a", "payment_intent_id": "i"}, authenticated_user_id="a"
    )
    with pytest.raises(ValueError, match="Payment intent"):
        context.legacy_config(AgentCorePaymentsConfig(payment_manager_arn="arn:example", user_id="a"))


def test_fresh_configs_work_with_both_existing_frameworks():
    template = AgentCorePaymentsConfig(payment_manager_arn="arn:example", user_id="a", auto_session=True)
    context = PaymentInvocationContext.from_payload(
        {"user_id": "a", "payment_instrument_id": "w", "payment_session_id": "s"}, authenticated_user_id="a"
    )
    from bedrock_agentcore.payments.integrations.langgraph import AgentCorePaymentsMiddleware
    from bedrock_agentcore.payments.integrations.strands import AgentCorePaymentsPlugin

    with patch("bedrock_agentcore.payments.integrations.langgraph.middleware.PaymentManager"):
        middleware = AgentCorePaymentsMiddleware(context.legacy_config(template))
    plugin = AgentCorePaymentsPlugin(context.legacy_config(template))
    assert middleware.config is not plugin.config
    assert middleware.config.user_id == plugin.config.user_id == "a"
    assert middleware.config.payment_session_id == plugin.config.payment_session_id == "s"


@pytest.mark.parametrize("buyer", [" buyer-a", "buyer-a ", "\tbuyer-a", "buyer-a\n"])
def test_authenticated_buyer_cannot_be_normalized_into_another_identity(buyer):
    with pytest.raises(ValueError, match="surrounding whitespace"):
        PaymentInvocationContext.from_payload({"user_id": buyer}, authenticated_user_id=buyer)
    with pytest.raises(ValueError, match="surrounding whitespace"):
        PaymentInvocationContext(user_id=buyer)
