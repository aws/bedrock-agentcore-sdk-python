"""Merchant credential setup and rollback ownership behavior."""

from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from bedrock_agentcore.payments import PaymentClient

VENDORS = [
    ("Stripe", "stripeConfiguration", "stripe", "restricted_key", "restrictedKey", {}),
    (
        "PayPal",
        "payPalConfiguration",
        "payPal",
        "client_secret",
        "clientSecret",
        {"client_id": "client", "environment": "SANDBOX"},
    ),
    (
        "AmazonPay",
        "amazonPayConfiguration",
        "amazonPay",
        "authorization_token",
        "authorizationToken",
        {"merchant_id": "merchant", "store_id": "store", "environment": "SANDBOX", "amazon_pay_region": "EU"},
    ),
]


@pytest.fixture
def client():
    with (
        patch("bedrock_agentcore.payments.client.boto3.client"),
        patch("bedrock_agentcore.payments.client.IdentityClient"),
    ):
        client = PaymentClient(region_name="eu-west-1")
        client.identity_client.create_payment_credential_provider.return_value = {
            "credentialProviderArn": "provider-arn"
        }
        client.payments_cp_client.create_payment_manager.return_value = {
            "paymentManagerId": "manager",
            "paymentManagerArn": "manager-arn",
            "status": "CREATING",
        }
        client.payments_cp_client.create_payment_connector.return_value = {
            "paymentConnectorId": "connector",
            "status": "CREATING",
        }
        yield client


def setup(client, vendor="Stripe", credentials=None, **kwargs):
    return client.create_payment_manager_with_connector(
        "shop",
        None,
        "AWS_IAM",
        "role",
        {
            "name": "connector",
            "payment_credential_provider_config": {
                "name": "credential",
                "credential_provider_vendor": vendor,
                "credentials": credentials if credentials is not None else {"restricted_key": "private-value"},
            },
        },
        **kwargs,
    )


@pytest.mark.parametrize("vendor,config_name,connector_key,secret,wire_secret,fields", VENDORS)
@pytest.mark.parametrize("source", ["value", "reference"])
def test_provider_setup_exact_mapping(client, vendor, config_name, connector_key, secret, wire_secret, fields, source):
    credentials = dict(fields)
    if source == "value":
        credentials[secret] = "private-value"
    else:
        credentials[secret + "_config"] = {"secret_id": "customer-secret", "json_key": "value"}
    setup(client, vendor, credentials)
    sent = client.identity_client.create_payment_credential_provider.call_args.kwargs
    assert sent["credential_provider_vendor"] == vendor
    config = sent["provider_configuration_input"][config_name]
    if source == "value":
        assert config[wire_secret] == "private-value"
        # Source/config fields require the external-secrets account gate, even for MANAGED.
        assert wire_secret + "Source" not in config
        assert wire_secret + "Config" not in config
    else:
        assert config[wire_secret + "Config"] == {"secretId": "customer-secret", "jsonKey": "value"}
        assert config[wire_secret + "Source"] == "EXTERNAL"
        assert wire_secret not in config
    connector = client.payments_cp_client.create_payment_connector.call_args.kwargs
    assert connector["credentialProviderConfigurations"] == [{connector_key: {"credentialProviderArn": "provider-arn"}}]
    assert connector["type"] == vendor
    if vendor == "AmazonPay":
        assert config["amazonPayRegion"] == "EU"


@pytest.mark.parametrize("region", ["NA", "EU"])
def test_amazon_pay_regions(region):
    config = PaymentClient._build_provider_config_input(
        {
            "credential_provider_vendor": "AmazonPay",
            "credentials": {
                "merchant_id": "m",
                "store_id": "s",
                "authorization_token": "token",
                "environment": "LIVE",
                "amazon_pay_region": region,
            },
        }
    )
    assert config["amazonPayConfiguration"]["amazonPayRegion"] == region


@pytest.mark.parametrize("source", ["value", "reference"])
def test_amazon_pay_jp_is_rejected_without_side_effects(client, source):
    credentials = {
        "merchant_id": "merchant",
        "store_id": "store",
        "environment": "SANDBOX",
        "amazon_pay_region": "JP",
    }
    if source == "value":
        credentials["authorization_token"] = "private-value"
    else:
        credentials["authorization_token_config"] = {"secret_id": "customer-secret", "json_key": "value"}

    # Measure setup calls separately from client constructor metadata inspection.
    client.identity_client.reset_mock()
    client.payments_cp_client.reset_mock()

    with pytest.raises(ClientError, match="amazon_pay_region must be NA or EU"):
        setup(client, "AmazonPay", credentials)

    assert client.identity_client.mock_calls == []
    assert client.payments_cp_client.mock_calls == []


@pytest.mark.parametrize(
    "credentials",
    [
        {},
        {"restricted_key": ""},
        {"restricted_key": None},
        {"restricted_key": " "},
        {"restricted_key": "private-value", "restricted_key_config": {"secret_id": "s", "json_key": "k"}},
        {"restricted_key_config": {}},
        {"restricted_key_config": {"secret_id": "s"}},
        {"restricted_key_config": {"secret_id": "s", "json_key": ""}},
        {"restricted_key_config": {"secret_id": "s", "json_key": "k", "extra": "private-value"}},
        {"restricted_key": "private-value", "unknown": "private-value"},
    ],
)
def test_invalid_source_fails_without_side_effects(client, credentials, caplog):
    with pytest.raises(ClientError):
        setup(client, credentials=credentials)
    client.identity_client.create_payment_credential_provider.assert_not_called()
    client.payments_cp_client.create_payment_manager.assert_not_called()
    assert "private-value" not in caplog.text


@pytest.mark.parametrize(
    "vendor,credentials",
    [
        ("PayPal", {"client_id": "id", "client_secret": "private-value"}),
        ("PayPal", {"client_id": "id", "client_secret": "private-value", "environment": "test"}),
        (
            "AmazonPay",
            {
                "merchant_id": "m",
                "store_id": "s",
                "authorization_token": "private-value",
                "environment": "SANDBOX",
                "amazon_pay_region": "us-east-1",
            },
        ),
        (
            "AmazonPay",
            {"merchant_id": "m", "store_id": "s", "authorization_token": "private-value", "environment": "SANDBOX"},
        ),
    ],
)
def test_required_provider_settings(client, vendor, credentials):
    with pytest.raises(ClientError):
        setup(client, vendor, credentials)
    client.identity_client.create_payment_credential_provider.assert_not_called()


def test_stripe_optional_publishable_key_is_preserved():
    config = PaymentClient._build_provider_config_input(
        {
            "credential_provider_vendor": "Stripe",
            "credentials": {"restricted_key": "rk_test_value", "publishable_key": "pk_test_value"},
        }
    )
    assert config["stripeConfiguration"]["publishableKey"] == "pk_test_value"


@pytest.mark.parametrize("stage", ["provider", "manager", "connector"])
def test_conflict_does_not_delete_preexisting_resource(client, stage):
    error = ClientError({"Error": {"Code": "ConflictException", "Message": "private-value"}}, "Create")
    if stage == "provider":
        client.identity_client.create_payment_credential_provider.side_effect = error
    else:
        getattr(client.payments_cp_client, f"create_payment_{stage}").side_effect = error
    with pytest.raises(ClientError) as exc:
        setup(client, credentials={"restricted_key_config": {"secret_id": "customer-secret", "json_key": "key"}})
    assert "private-value" not in str(exc.value)
    if stage == "provider":
        client.identity_client.delete_payment_credential_provider.assert_not_called()
    else:
        client.identity_client.delete_payment_credential_provider.assert_called_once_with(name="credential")
    if stage in ("provider", "manager"):
        client.payments_cp_client.delete_payment_manager.assert_not_called()
    client.payments_cp_client.delete_payment_connector.assert_not_called()


@pytest.mark.parametrize("stage", ["manager", "connector"])
def test_readiness_failure_rolls_back_created_resources(client, stage):
    client._wait_for_status = MagicMock(
        side_effect=(
            TimeoutError("not ready") if stage == "manager" else [{"status": "READY"}, TimeoutError("not ready")]
        )
    )
    with pytest.raises(ClientError):
        setup(client, wait_for_ready=True)
    client.payments_cp_client.delete_payment_manager.assert_called_once()
    client.identity_client.delete_payment_credential_provider.assert_called_once_with(name="credential")
    if stage == "connector":
        client.payments_cp_client.delete_payment_connector.assert_called_once()
    else:
        client.payments_cp_client.delete_payment_connector.assert_not_called()


@pytest.mark.parametrize("error", [ValueError("private-value"), RuntimeError("private-value")])
def test_provider_failure_redacts_arbitrary_exception(client, error, caplog):
    client.identity_client.create_payment_credential_provider.side_effect = error
    with pytest.raises(ClientError) as exc:
        setup(client)
    assert "private-value" not in str(exc.value) + caplog.text
    assert exc.value.__cause__ is error


def test_provider_typed_dict_required_fields_on_python_310():
    from bedrock_agentcore.payments import AmazonPayCredentials, PayPalCredentials

    assert PayPalCredentials.__required_keys__ == {"client_id", "environment"}
    assert AmazonPayCredentials.__required_keys__ == {"merchant_id", "store_id", "environment", "amazon_pay_region"}


def test_supported_vendor_message_uses_dispatch_registry(client):
    with pytest.raises(ValueError) as exc:
        client._build_provider_config_input({"credential_provider_vendor": "unknown", "credentials": {}})
    assert str(exc.value).endswith(", ".join(client._CONNECTOR_PROVIDER_KEYS))
    client.identity_client.create_payment_credential_provider.assert_not_called()


@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("create_payment_manager", {"name": "manager", "role_arn": "role"}),
        ("get_payment_manager", {"payment_manager_id": "manager"}),
        ("list_payment_managers", {}),
        ("update_payment_manager", {"payment_manager_id": "manager"}),
        ("delete_payment_manager", {"payment_manager_id": "manager"}),
        (
            "create_payment_connector",
            {
                "payment_manager_id": "manager",
                "name": "connector",
                "connector_type": "Stripe",
                "credential_provider_configurations": [],
            },
        ),
        ("get_payment_connector", {"payment_manager_id": "manager", "payment_connector_id": "connector"}),
        ("list_payment_connectors", {"payment_manager_id": "manager"}),
        ("update_payment_connector", {"payment_manager_id": "manager", "payment_connector_id": "connector"}),
        ("delete_payment_connector", {"payment_manager_id": "manager", "payment_connector_id": "connector"}),
        (
            "rotate_payment_connector_credentials",
            {"payment_manager_id": "manager", "payment_connector_id": "connector", "secrets": ["API_KEY"]},
        ),
    ],
)
def test_control_plane_logs_are_safe_but_application_retains_original_error(client, method, kwargs, caplog):
    original = ClientError(
        {
            "Error": {"Code": "ValidationException", "Message": "private-credential-value"},
            "ResponseMetadata": {"RequestId": "request-123"},
        },
        method,
    )
    getattr(client.payments_cp_client, method).side_effect = original
    with pytest.raises(ClientError) as exc:
        getattr(client, method)(**kwargs)
    assert exc.value is original
    assert "private-credential-value" not in caplog.text
    assert "ValidationException" in caplog.text and "request-123" in caplog.text
