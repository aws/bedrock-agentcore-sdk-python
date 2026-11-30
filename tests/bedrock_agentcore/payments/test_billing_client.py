"""AWS Billing setup without credentials, service-linked role creation, or runtime payment calls."""

from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from bedrock_agentcore.payments import PaymentClient, PaymentConnectorProvisionMode, PaymentConnectorType


@pytest.fixture
def client():
    with (
        patch("bedrock_agentcore.payments.client.boto3.client"),
        patch("bedrock_agentcore.payments.client.IdentityClient"),
    ):
        client = PaymentClient(region_name="us-west-2")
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


def setup(client, config=None, **kwargs):
    return client.create_payment_manager_with_connector(
        "billing-manager",
        None,
        "AWS_IAM",
        "manager-execution-role",
        {"name": "billing", "aws_billing": True} if config is None else config,
        **kwargs,
    )


@pytest.mark.parametrize("connector_type", [PaymentConnectorType.AWS_BILLING, PaymentConnectorType.AWS_BILLING.value])
def test_billing_enum_and_credential_free_create(client, connector_type):
    result = client.create_payment_connector(
        "manager",
        "billing",
        connector_type,
        client_token="00000000-0000-4000-8000-000000000001",
    )
    assert result == {"paymentConnectorId": "connector", "status": "CREATING"}
    client.payments_cp_client.create_payment_connector.assert_called_once_with(
        paymentManagerId="manager",
        name="billing",
        type="AwsBilling",
        credentialProviderConfigurations=[],
        clientToken="00000000-0000-4000-8000-000000000001",
    )
    client.identity_client.create_payment_credential_provider.assert_not_called()


@pytest.mark.parametrize("credentials", [None, []])
@pytest.mark.parametrize("mode", [None, "MANUAL", PaymentConnectorProvisionMode.MANUAL])
def test_billing_empty_credentials_manual_modes(client, credentials, mode):
    client.create_payment_connector("manager", "billing", "AwsBilling", credentials, provision_mode=mode)
    sent = client.payments_cp_client.create_payment_connector.call_args.kwargs
    assert sent["credentialProviderConfigurations"] == []
    if mode is not None:
        assert sent["provisionMode"] == "MANUAL"


@pytest.mark.parametrize("credentials", [[{"coinbaseCDP": {"credentialProviderArn": "private"}}], {}, "private"])
@pytest.mark.parametrize("connector_type", [PaymentConnectorType.AWS_BILLING, PaymentConnectorType.AWS_BILLING.value])
def test_billing_rejects_credentials_before_calls(client, credentials, connector_type):
    with pytest.raises(ValueError, match="cannot use credential") as exc:
        client.create_payment_connector("manager", "billing", connector_type, credentials)
    assert "private" not in str(exc.value)
    client.payments_cp_client.create_payment_connector.assert_not_called()


@pytest.mark.parametrize("mode", ["QUICK_CREATE", PaymentConnectorProvisionMode.QUICK_CREATE, "unknown"])
@pytest.mark.parametrize("connector_type", [PaymentConnectorType.AWS_BILLING, PaymentConnectorType.AWS_BILLING.value])
def test_billing_rejects_oauth_or_unknown_mode(client, mode, connector_type):
    with pytest.raises(ValueError, match="MANUAL"):
        client.create_payment_connector("manager", "billing", connector_type, provision_mode=mode)
    client.payments_cp_client.create_payment_connector.assert_not_called()


@pytest.mark.parametrize("vendor", ["CoinbaseCDP", "StripePrivy"])
def test_other_providers_still_require_credentials_argument(client, vendor):
    with pytest.raises(ValueError, match="required for non-billing"):
        client.create_payment_connector("manager", "connector", vendor)
    client.payments_cp_client.create_payment_connector.assert_not_called()


def test_billing_one_step_has_no_credential_provider_or_role_input(client):
    result = setup(client)
    assert set(result) == {"paymentManager", "paymentConnector"}
    assert result["paymentConnector"]["providerType"] == "AwsBilling"
    assert not client.identity_client.method_calls
    sent = client.payments_cp_client.create_payment_connector.call_args.kwargs
    assert sent["type"] == "AwsBilling" and sent["credentialProviderConfigurations"] == []
    assert "roleArn" not in sent and "connectorConfiguration" not in sent
    assert client.payments_cp_client.create_payment_manager.call_args.kwargs["roleArn"] == "manager-execution-role"


@pytest.mark.parametrize(
    "extra",
    [
        {"payment_credential_provider_config": {}},
        {"provision_mode": "QUICK_CREATE"},
        {"quick_create": True},
        {"iamRoleArn": "private-role"},
        {"awsBilling": {"iamRoleArn": "private-role"}},
        {"connectorConfiguration": {"awsBilling": {"iamRoleArn": "private-role"}}},
    ],
)
def test_mixed_billing_setup_rejected_before_resource_creation(client, extra):
    with pytest.raises(ValueError, match="accepts only") as exc:
        setup(client, {"name": "billing", "aws_billing": True, **extra})
    assert "private-role" not in str(exc.value)
    assert not client.payments_cp_client.method_calls
    assert not client.identity_client.method_calls


@pytest.mark.parametrize(
    "config",
    [
        {"aws_billing": True},
        {"name": " ", "aws_billing": True},
        {"name": "billing", "aws_billing": "true"},
        {"name": "billing", "aws_billing": 1},
    ],
)
def test_invalid_billing_selection_and_name(client, config):
    with pytest.raises(ValueError):
        setup(client, config)
    assert not client.payments_cp_client.method_calls


def test_billing_readiness_tracks_ids_before_polling(client):
    client.payments_cp_client.get_payment_manager.return_value = {"status": "READY"}
    client.payments_cp_client.get_payment_connector.return_value = {"status": "READY"}
    result = setup(client, wait_for_ready=True, poll_interval=0)
    assert result["paymentManager"]["status"] == "READY"
    assert result["paymentConnector"]["status"] == "READY"
    assert result["paymentManager"]["paymentManagerArn"] == "manager-arn"
    assert not client.identity_client.method_calls


@pytest.mark.parametrize("stage", ["manager", "connector"])
def test_billing_timeout_rolls_back_only_created_resources(client, stage):
    client._wait_for_status = MagicMock(
        side_effect=[TimeoutError("timeout")] if stage == "manager" else [{"status": "READY"}, TimeoutError("timeout")]
    )
    with pytest.raises(ClientError):
        setup(client, wait_for_ready=True)
    client.payments_cp_client.delete_payment_manager.assert_called_once_with(paymentManagerId="manager")
    if stage == "connector":
        client.payments_cp_client.delete_payment_connector.assert_called_once_with(
            paymentManagerId="manager", paymentConnectorId="connector"
        )
    else:
        client.payments_cp_client.delete_payment_connector.assert_not_called()
    assert not client.identity_client.method_calls


@pytest.mark.parametrize("stage", ["manager", "connector"])
def test_existing_name_conflict_never_deletes_existing_resource(client, stage):
    error = ClientError({"Error": {"Code": "ResourceAlreadyExistsException", "Message": "already exists"}}, "Create")
    getattr(client.payments_cp_client, f"create_payment_{stage}").side_effect = error
    with pytest.raises(ClientError):
        setup(client)
    client.payments_cp_client.delete_payment_connector.assert_not_called()
    if stage == "manager":
        client.payments_cp_client.delete_payment_manager.assert_not_called()
    else:
        client.payments_cp_client.delete_payment_manager.assert_called_once_with(paymentManagerId="manager")
    assert not client.identity_client.method_calls


@pytest.mark.parametrize(
    "connector_type", [value for value in PaymentConnectorType if value != PaymentConnectorType.AWS_BILLING]
)
def test_connector_enum_serializes_value(client, connector_type):
    client.create_payment_connector("manager", "connector", connector_type, [])
    assert client.payments_cp_client.create_payment_connector.call_args.kwargs["type"] == connector_type.value
