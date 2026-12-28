"""A real PaymentManager with only the network calls stubbed.

Tests that exercise ``pre_sign_policy`` need the real selection logic, because the policy
now runs on the option the manager selects. ``process_payment`` is the point where value
moves, so ``process_payment.assert_not_called()`` means nothing was signed.
"""

import base64
import json
from unittest.mock import MagicMock, patch

from bedrock_agentcore.payments.manager import PaymentManager


def make_signer(network: str = "ETHEREUM") -> PaymentManager:
    session = MagicMock(region_name="us-east-1")
    with patch("bedrock_agentcore.payments.manager.boto3.Session", return_value=session):
        pm = PaymentManager(
            payment_manager_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:payment-manager/pm-1",
            region_name="us-east-1",
        )
    pm.get_payment_instrument = MagicMock(
        return_value={"paymentInstrumentDetails": {"embeddedCryptoWallet": {"network": network}}}
    )
    pm.process_payment = MagicMock(
        return_value={
            "paymentOutput": {
                "cryptoX402": {"payload": {"signature": "0xsig"}},
                "mpp": {"paymentCredential": "cred"},
            }
        }
    )
    return pm


def accept(pay_to: str, network: str = "base-sepolia", asset: str = "0xUSDC", amount: str = "100") -> dict:
    return {"scheme": "exact", "network": network, "payTo": pay_to, "maxAmountRequired": amount, "asset": asset}


def x402_body(*accepts: dict, version: int = 1) -> dict:
    return {"statusCode": 402, "headers": {}, "body": {"x402Version": version, "accepts": list(accepts)}}


def v2_header_value(*accepts: dict) -> str:
    return base64.b64encode(json.dumps({"x402Version": 2, "accepts": list(accepts)}).encode()).decode()


def mpp_header_value(recipient: str, chain_id: int = 84532, currency: str = "0xUSDC", cid: str = "c1") -> str:
    request = {"amount": "100", "currency": currency, "recipient": recipient, "methodDetails": {"chainId": chain_id}}
    encoded = base64.urlsafe_b64encode(json.dumps(request).encode()).decode().rstrip("=")
    return f'Payment id="{cid}", realm="r", method="evm", intent="charge", request="{encoded}"'
