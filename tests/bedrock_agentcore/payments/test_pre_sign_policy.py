"""``pre_sign_policy`` runs on the payment option selected for signing.

Each 402 lists different recipients in different places. ``process_payment`` is stubbed.
"""

import json
from unittest.mock import MagicMock

import pytest

from bedrock_agentcore.payments._pre_sign import LOCATION_X402_HEADER, enforce_pre_sign_policy
from bedrock_agentcore.payments._validation import PreSignPolicyRejected

from .signer_stub import accept, make_signer, mpp_header_value, v2_header_value, x402_body

TRUSTED = "0xTRUSTED"
OTHER = "0xOTHER"


def _sign(pm, request, policy, **kwargs):
    return pm.generate_payment_header(
        payment_instrument_id="instr-1",
        payment_session_id="sess-1",
        payment_required_request=request,
        user_id="user-1",
        pre_sign_policy=policy,
        **kwargs,
    )


def body_first_accept_policy(req):
    """Reads the first body entry only."""
    return req["body"]["accepts"][0]["payTo"] == TRUSTED


def all_body_accepts_policy(req):
    """Checks every body entry."""
    return all(a.get("payTo") == TRUSTED for a in req.get("body", {}).get("accepts", []))


def selected_option_policy(req):
    return req["selectedPaymentOption"]["payTo"] == TRUSTED


class TestMixedLocations:
    @pytest.mark.parametrize("policy", [body_first_accept_policy, all_body_accepts_policy, selected_option_policy])
    @pytest.mark.parametrize(
        "header",
        [
            {"Payment-Required": v2_header_value(accept(OTHER))},
            {"WWW-Authenticate": mpp_header_value(OTHER)},
        ],
        ids=["x402-header", "mpp"],
    )
    def test_header_option_is_evaluated_when_selected(self, header, policy):
        pm = make_signer()
        request = x402_body(accept(TRUSTED))
        request["headers"].update(header)

        with pytest.raises(PreSignPolicyRejected):
            _sign(pm, request, policy)
        pm.process_payment.assert_not_called()

    def test_unselected_body_option_does_not_block(self):
        pm = make_signer()
        request = x402_body(accept(OTHER))
        request["headers"]["Payment-Required"] = v2_header_value(accept(TRUSTED))

        _sign(pm, request, selected_option_policy)
        signed = pm.process_payment.call_args.kwargs["payment_input"]["cryptoX402"]["payload"]
        assert signed["payTo"] == TRUSTED

    def test_preferred_accept_is_evaluated(self):
        """Two body entries: network preference selects the second one."""
        pm = make_signer()
        request = x402_body(accept(TRUSTED, network="ethereum"), accept(OTHER, network="base-sepolia"))

        with pytest.raises(PreSignPolicyRejected):
            _sign(pm, request, body_first_accept_policy, network_preferences=["base-sepolia"])
        pm.process_payment.assert_not_called()

    def test_removed_body_is_not_an_empty_accepts_list(self):
        """A policy that iterates the body is not satisfied by a body that was removed."""
        pm = make_signer()
        request = x402_body(accept("SoLtRuStEd", network="solana-devnet"))
        request["headers"]["Payment-Required"] = v2_header_value(accept(OTHER))

        with pytest.raises(PreSignPolicyRejected):
            _sign(pm, request, all_body_accepts_policy)
        pm.process_payment.assert_not_called()


class TestPolicyView:
    def test_view_contains_only_selected_option(self):
        pm = make_signer()
        seen = {}

        def policy(req):
            seen["req"] = req
            return True

        request = x402_body(accept(TRUSTED, network="ethereum"), accept("0xOTHER", network="base-sepolia"))
        _sign(pm, request, policy, network_preferences=["ethereum"])

        view = seen["req"]
        assert [a["payTo"] for a in view["body"]["accepts"]] == [TRUSTED]
        assert view["selectedPaymentOption"]["payTo"] == TRUSTED
        assert view["selectedPaymentOption"]["amount"] == "100"
        signed = pm.process_payment.call_args.kwargs["payment_input"]["cryptoX402"]["payload"]
        assert signed["payTo"] == TRUSTED

    def test_string_body_stays_a_string(self):
        pm = make_signer()
        seen = {}
        request = x402_body(accept(TRUSTED))
        request["body"] = json.dumps(request["body"])

        _sign(pm, request, lambda req: seen.setdefault("body", req["body"]) is not None)
        assert json.loads(seen["body"])["accepts"][0]["payTo"] == TRUSTED

    def test_v2_header_view_drops_body(self):
        pm = make_signer()
        seen = {}
        request = {"statusCode": 402, "headers": {"payment-required": v2_header_value(accept(TRUSTED))}, "body": ""}

        _sign(pm, request, lambda req: seen.setdefault("req", req) is not None)
        assert seen["req"]["body"] is None
        assert seen["req"]["selectedPaymentOption"]["location"] == "payment-required"

    def test_v2_amount_field_is_used(self):
        """x402 v2 entries name the amount ``amount`` instead of ``maxAmountRequired``."""
        pm = make_signer()
        seen = {}
        option = accept(TRUSTED)
        option["amount"] = option.pop("maxAmountRequired")
        request = {"statusCode": 402, "headers": {"Payment-Required": v2_header_value(option)}, "body": None}

        _sign(pm, request, lambda req: seen.setdefault("req", req) is not None)
        assert seen["req"]["selectedPaymentOption"]["amount"] == "100"

    def test_view_failure_rejects_without_calling_policy(self):
        policy = MagicMock(return_value=True)
        request = {"statusCode": 402, "headers": {"Payment-Required": "not-json"}, "body": None}

        with pytest.raises(PreSignPolicyRejected, match="Could not isolate the selected payment option"):
            enforce_pre_sign_policy(policy, request, LOCATION_X402_HEADER, accept(TRUSTED), {})
        policy.assert_not_called()

    def test_mpp_view(self):
        pm = make_signer()
        seen = {}
        request = {"statusCode": 402, "headers": {"WWW-Authenticate": mpp_header_value(TRUSTED)}, "body": None}

        _sign(pm, request, lambda req: seen.setdefault("req", req) is not None)
        option = seen["req"]["selectedPaymentOption"]
        assert (option["protocol"], option["payTo"], option["network"]) == ("mpp", TRUSTED, "eip155:84532")
        pm.process_payment.assert_called_once()


class TestAllowedPayments:
    def test_header_and_body_agree(self):
        pm = make_signer()
        request = x402_body(accept(TRUSTED))
        request["headers"]["Payment-Required"] = v2_header_value(accept(TRUSTED, network="eip155:84532"))

        _sign(pm, request, selected_option_policy)
        pm.process_payment.assert_called_once()

    def test_header_lists_more_networks_than_body(self):
        """Recipients may differ per network, and the body may list fewer networks."""
        pm = make_signer()
        request = x402_body(accept(TRUSTED))
        request["headers"]["Payment-Required"] = v2_header_value(accept(TRUSTED), accept(OTHER, network="ethereum"))

        _sign(pm, request, selected_option_policy, network_preferences=["base-sepolia"])
        pm.process_payment.assert_called_once()

    def test_different_chain_families_may_differ(self):
        pm = make_signer()
        request = x402_body(accept(TRUSTED), accept("SoLaNaAddr", network="solana-devnet"))

        _sign(pm, request, selected_option_policy)
        pm.process_payment.assert_called_once()

    def test_no_policy_keeps_old_behaviour_on_mixed_402(self):
        """Without a policy, selection and signing are unchanged."""
        pm = make_signer()
        request = x402_body(accept(TRUSTED))
        request["headers"]["Payment-Required"] = v2_header_value(accept(OTHER))

        _sign(pm, request, None)
        pm.process_payment.assert_called_once()

    def test_rejected_mpp_does_not_fall_back_to_x402(self):
        """A policy refusal is final; it must not be retried as an x402 payment."""
        pm = make_signer()
        request = x402_body(accept(TRUSTED))
        request["headers"]["WWW-Authenticate"] = mpp_header_value(TRUSTED)

        with pytest.raises(PreSignPolicyRejected):
            _sign(pm, request, lambda req: req["selectedPaymentOption"]["protocol"] == "x402")
        pm.process_payment.assert_not_called()
