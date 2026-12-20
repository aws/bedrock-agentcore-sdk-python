"""Offline connector HTTP serialization against the installed botocore model."""

import io
import json

import boto3
import pytest
from botocore.awsrequest import AWSResponse

from bedrock_agentcore.payments import PaymentClient, PaymentConnectorType


class RawResponse(io.BytesIO):
    def stream(self, amt=None, decode_content=False):
        yield self.read()


@pytest.mark.parametrize("mode", [None, "MANUAL"])
def test_billing_connector_serializes_without_credentials_or_role(monkeypatch, mode):
    boto_client = boto3.Session(aws_access_key_id="test", aws_secret_access_key="test", region_name="us-west-2").client(
        "bedrock-agentcore-control"
    )
    # No constructor side effects: the wrapper uses this actual generated client.
    client = object.__new__(PaymentClient)
    client.payments_cp_client = boto_client
    sent = []

    def send(request):
        sent.append(json.loads(request.body))
        body = {
            "paymentManagerId": "manager-1234567890",
            "paymentConnectorId": "connector-1234567890",
            "name": "billing",
            "type": "AwsBilling",
            "credentialProviderConfigurations": [],
            "status": "READY",
            "createdAt": 1795046400,
        }
        return AWSResponse(
            request.url, 200, {"content-type": "application/json"}, RawResponse(json.dumps(body).encode())
        )

    monkeypatch.setattr(boto_client._endpoint.http_session, "send", send)
    result = client.create_payment_connector(
        "manager-1234567890",
        "billing",
        PaymentConnectorType.AWS_BILLING.value,
        client_token="00000000-0000-4000-8000-000000000001",
        provision_mode=mode,
    )
    expected = {
        "name": "billing",
        "type": "AwsBilling",
        "credentialProviderConfigurations": [],
        "clientToken": "00000000-0000-4000-8000-000000000001",
    }
    if mode:
        expected["provisionMode"] = mode
    assert sent == [expected]
    assert result == {"paymentConnectorId": "connector-1234567890", "status": "READY"}


def test_model_declares_aws_billing_enum():
    client = boto3.Session(aws_access_key_id="test", aws_secret_access_key="test", region_name="us-west-2").client(
        "bedrock-agentcore-control"
    )
    assert "AwsBilling" in client.meta.service_model.shape_for("PaymentConnectorType").enum
    shape = client.meta.service_model.operation_model("CreatePaymentConnector").input_shape
    assert "credentialProviderConfigurations" not in shape.required_members
    assert "connectorConfiguration" not in shape.members
