"""Offline wire tests against the installed, unmodified botocore models.

These tests use dummy credentials and never contact AWS.
"""

import io
import json
from datetime import datetime, timezone

import boto3
import pytest
from botocore.awsrequest import AWSResponse
from botocore.config import Config
from botocore.exceptions import ReadTimeoutError

from bedrock_agentcore.payments import PaymentClient, PaymentManager

ARN = "arn:aws:bedrock-agentcore:us-west-2:123456789012:payment-manager/shop-1234567890"
INTENT_ID = "payment-intent-123456789012345"
CONNECTOR_ID = "pc-1234567890"
SESSION = {"aws_access_key_id": "test", "aws_secret_access_key": "test", "region_name": "us-west-2"}
NOW = 1795046400


class RawResponse(io.BytesIO):
    def stream(self, amt=None, decode_content=False):
        yield self.read()


def response(body, status=200):
    return AWSResponse(
        "https://example.invalid",
        status,
        {"content-type": "application/json", "x-amzn-requestid": "request-123"},
        RawResponse(json.dumps(body).encode()),
    )


@pytest.fixture
def session():
    return boto3.Session(**SESSION)


def checkout(currency="EUR"):
    return {
        "merchant": {"name": "Shop"},
        "lineItems": [{"sku": "item", "quantity": 2, "amount": {"value": "5.00", "currency": currency}}],
        "totalAmount": {"value": "11.00", "currency": currency},
        "amountBreakdown": {"shipping": {"value": "1.00", "currency": currency}},
        "amountMode": "EXACT",
        "returnUrl": "https://shop.example/return",
        "referenceId": "order-1",
    }


def intent(currency="EUR"):
    return {
        "paymentIntentId": INTENT_ID,
        "paymentManagerArn": ARN,
        "version": 1,
        "buyerApprovalStatus": "BUYER_APPROVAL_CONFIRMED",
        "paymentConnectorId": CONNECTOR_ID,
        "checkoutDetails": checkout(currency),
        "status": "INITIATED",
        "createdAt": NOW,
        "updatedAt": NOW,
    }


def capture():
    return {
        "captureId": "capture-1",
        "captureAmount": {"value": "1.00", "currency": "EUR"},
        "status": "CAPTURE_PENDING",
        "createdAt": NOW,
        "updatedAt": NOW,
    }


@pytest.mark.parametrize("auth", ["iam", "bearer", "provider"])
@pytest.mark.parametrize(
    "operation",
    [
        "create_payment_intent",
        "get_payment_intent",
        "create_buyer_approval_url",
        "initiate_payment_intent",
        "authorize_payment_intent",
        "capture_payment_intent",
        "cancel_payment_intent",
    ],
)
def test_actual_intent_wire_contract(session, monkeypatch, auth, operation):
    tokens = iter(["jwt-1", "jwt-2"])
    auth_args = (
        {}
        if auth == "iam"
        else ({"bearer_token": "jwt-static"} if auth == "bearer" else {"token_provider": lambda: next(tokens)})
    )
    manager = PaymentManager(ARN, boto3_session=session, agent_name="shopping-agent", **auth_args)
    args = {"user_id": "buyer", "payment_intent_id": INTENT_ID}
    body = {"paymentIntent": intent()}
    if operation != "get_payment_intent":
        args["client_token"] = "11111111-1111-4111-8111-111111111111"
    if operation == "create_payment_intent":
        args.pop("payment_intent_id")
        args.update(payment_connector_id=CONNECTOR_ID, capture_strategy="FUTURE", checkout_details=checkout())
    elif operation == "create_buyer_approval_url":
        args["parent_origin"] = "https://shop.example"
        body = {
            "paymentIntentId": INTENT_ID,
            "paymentIntentVersion": 1,
            "buyerApprovalUrl": "https://approval.example/opaque",
            "expiresAt": NOW,
        }
    elif operation == "initiate_payment_intent":
        body = {
            "paymentManagerArn": ARN,
            "paymentConnectorId": CONNECTOR_ID,
            "paymentIntentId": INTENT_ID,
            "partnerIntentReference": "partner-1",
            "partnerIntentData": {"nested": [True, None, 123, {"decimal": "1.00"}]},
        }
    elif operation == "authorize_payment_intent":
        args["partner_callback_result"] = "callback-sensitive"
        body["capture"] = capture()
    elif operation == "capture_payment_intent":
        args["capture_amount"] = {"value": "1.00", "currency": "EUR"}
        body["capture"] = capture()
    sent = []

    def send(request):
        sent.append(request)
        return response(body)

    monkeypatch.setattr(manager._payment_client._endpoint.http_session, "send", send)
    result = getattr(manager, operation)(**args)
    request = sent[0]
    headers = {k.lower(): v.decode() if isinstance(v, bytes) else v for k, v in request.headers.items()}
    assert headers["x-amzn-bedrock-agentcore-payments-agent-name"] == "shopping-agent"
    if auth == "iam":
        assert headers["authorization"].startswith("AWS4-HMAC-SHA256")
        assert headers["x-amzn-bedrock-agentcore-payments-user-id"] == "buyer"
    else:
        assert headers["authorization"] == ("Bearer jwt-static" if auth == "bearer" else "Bearer jwt-1")
        assert "x-amzn-bedrock-agentcore-payments-user-id" not in headers
    wire = json.loads(request.body)
    assert wire["paymentManagerArn"] == ARN
    if operation != "get_payment_intent":
        assert wire["clientToken"] == "11111111-1111-4111-8111-111111111111"
    if operation == "create_payment_intent":
        assert wire["checkoutDetails"] == checkout()
        assert result["checkoutDetails"] == checkout()
    if operation == "initiate_payment_intent":
        assert result["partnerIntentData"] == body["partnerIntentData"]
    if operation in ("authorize_payment_intent", "capture_payment_intent"):
        assert result["paymentIntent"]["status"] == "INITIATED"
        assert result["capture"]["status"] == "CAPTURE_PENDING"
    if operation == "create_buyer_approval_url":
        assert result["expiresAt"] == datetime.fromtimestamp(NOW, timezone.utc)


def test_capture_transport_retry_reuses_token_and_refreshes_jwt(session, monkeypatch):
    tokens = iter(["jwt-first", "jwt-second"])
    manager = PaymentManager(
        ARN,
        boto3_session=session,
        token_provider=lambda: next(tokens),
        boto_client_config=Config(retries={"mode": "standard", "max_attempts": 1}),
    )
    sent = []

    def send(request):
        sent.append(request)
        if len(sent) == 1:
            raise ReadTimeoutError(endpoint_url=request.url)
        return response({"paymentIntent": intent(), "capture": capture()})

    monkeypatch.setattr(manager._payment_client._endpoint.http_session, "send", send)
    monkeypatch.setattr("time.sleep", lambda _: None)
    result = manager.capture_payment_intent(INTENT_ID, client_token="11111111-1111-4111-8111-111111111111")
    assert len(sent) == 2
    assert [json.loads(r.body)["clientToken"] for r in sent] == [
        "11111111-1111-4111-8111-111111111111",
        "11111111-1111-4111-8111-111111111111",
    ]
    assert [r.headers["Authorization"] for r in sent] == ["Bearer jwt-first", "Bearer jwt-second"]
    assert result["capture"]["status"] == "CAPTURE_PENDING"


@pytest.mark.parametrize("currency", ["USD", "EUR"])
def test_generated_currency_contract(session, monkeypatch, currency):
    manager = PaymentManager(ARN, boto3_session=session)
    model = manager._payment_client.meta.service_model
    assert set(model.shape_for("PaymentIntentCurrency").enum) >= {"USD", "EUR"}
    sent = []

    def send(request):
        sent.append(request)
        return response({"paymentIntent": intent(currency)})

    monkeypatch.setattr(manager._payment_client._endpoint.http_session, "send", send)
    result = manager.create_payment_intent(
        CONNECTOR_ID, "FUTURE", checkout(currency), client_token="22222222-2222-4222-8222-222222222222"
    )
    assert json.loads(sent[0].body)["checkoutDetails"] == result["checkoutDetails"] == checkout(currency)


@pytest.mark.parametrize(
    "vendor,credentials,key",
    [
        ("Stripe", {"restricted_key": "rk_test_dummy", "publishable_key": "pk_test_dummy"}, "stripeConfiguration"),
        ("PayPal", {"client_id": "dummy", "client_secret": "dummy", "environment": "SANDBOX"}, "payPalConfiguration"),
        *[
            (
                "AmazonPay",
                {
                    "merchant_id": "merchant",
                    "store_id": "store",
                    "authorization_token": "dummy",
                    "environment": "SANDBOX",
                    "amazon_pay_region": region,
                },
                "amazonPayConfiguration",
            )
            for region in ("NA", "EU")
        ],
    ],
)
@pytest.mark.parametrize("external", [False, True])
def test_generated_provider_contract(session, monkeypatch, vendor, credentials, key, external):
    client = session.client("bedrock-agentcore-control")
    credentials = dict(credentials)
    if external:
        secret = {"Stripe": "restricted_key", "PayPal": "client_secret", "AmazonPay": "authorization_token"}[vendor]
        credentials.pop(secret)
        credentials[secret + "_config"] = {"secret_id": "customer-secret", "json_key": "value"}
    config = PaymentClient._build_provider_config_input(
        {
            "credential_provider_vendor": vendor,
            "credentials": credentials,
        }
    )
    sent = []

    def send(request):
        sent.append(request)
        return response(
            {
                "name": "merchant",
                "credentialProviderVendor": vendor,
                "credentialProviderArn": "arn:aws:bedrock-agentcore:us-west-2:123456789012:token-vault/default",
            }
        )

    monkeypatch.setattr(client._endpoint.http_session, "send", send)
    client.create_payment_credential_provider(
        name="merchant",
        credentialProviderVendor=vendor,
        providerConfigurationInput=config,
    )
    assert json.loads(sent[0].body)["providerConfigurationInput"] == config
    if vendor == "AmazonPay":
        assert config[key]["amazonPayRegion"] == credentials["amazon_pay_region"]


@pytest.mark.parametrize("code,status", [("AccessDeniedException", 403), ("ValidationException", 400)])
def test_service_errors_keep_identifiers_without_sensitive_text(session, monkeypatch, code, status):
    from bedrock_agentcore.payments import PaymentError

    manager = PaymentManager(ARN, boto3_session=session)
    monkeypatch.setattr(
        manager._payment_client._endpoint.http_session,
        "send",
        lambda request: response({"__type": code, "message": "private-callback"}, status),
    )
    with pytest.raises(PaymentError) as exc:
        manager.authorize_payment_intent(
            INTENT_ID,
            partner_callback_result="private-callback",
            client_token="11111111-1111-4111-8111-111111111111",
        )
    assert exc.value.code == code
    assert exc.value.request_id == "request-123"
    assert "private-callback" not in str(exc.value)
    assert exc.value.__suppress_context__


def test_serializer_validation_does_not_echo_callback(session):
    from bedrock_agentcore.payments import PaymentError

    manager = PaymentManager(ARN, boto3_session=session)
    with pytest.raises(PaymentError) as exc:
        manager.authorize_payment_intent(INTENT_ID, partner_callback_result={"secret": "private-callback"})
    assert exc.value.code == "ParamValidationError"
    assert "private-callback" not in str(exc.value)
    assert exc.value.__suppress_context__
