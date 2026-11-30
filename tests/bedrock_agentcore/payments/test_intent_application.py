"""Application entrypoint ordering, optional imports and runnable framework demos."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/payments/payment_intent_invocation.py"


def load_example():
    spec = importlib.util.spec_from_file_location("payment_intent_invocation_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_application_buyer_mismatch_precedes_any_clients_cart_access_or_ui():
    example = load_example()
    cart, manager, ui = Mock(), Mock(), Mock()
    with pytest.raises(ValueError, match="application-authorized"):
        example.build_intent_tools(
            {"user_id": "other-buyer", "payment_intent_id": "another-intent"},
            authenticated_user_id="authenticated-buyer",
            load_authorized_payment=cart,
            manager_factory=manager,
            deliver_approval=ui,
        )
    cart.assert_not_called()
    manager.assert_not_called()
    ui.assert_not_called()


@pytest.mark.parametrize("framework", ["strands"])
def test_runnable_application_demo(framework, capsys):
    load_example().demo(framework)
    output = capsys.readouterr().out
    assert "approvalUrlDelivered" in output
    assert "https://" not in output


@pytest.mark.parametrize(
    "blocked,statement",
    [
        (
            ["strands", "langgraph", "langchain", "langchain_core"],
            "from bedrock_agentcore.payments import PaymentInvocationContext, PaymentIntentTools; "
            "from bedrock_agentcore.payments.integrations.config import AgentCorePaymentsConfig",
        ),
        (
            ["langgraph", "langchain", "langchain_core"],
            "from bedrock_agentcore.payments.integrations.strands import create_payment_intent_tools",
        ),
    ],
)
def test_framework_dependencies_remain_optional(blocked, statement):
    script = f"""
import importlib.abc
import sys
class BlockFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {blocked!r}:
            raise ModuleNotFoundError('Optional framework intentionally absent')
sys.meta_path.insert(0, BlockFramework())
{statement}
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_lazy_plugin_export_preserves_legacy_import():
    from bedrock_agentcore.payments import integrations
    from bedrock_agentcore.payments.integrations.strands import AgentCorePaymentsPlugin

    assert integrations.AgentCorePaymentsPlugin is AgentCorePaymentsPlugin
    with pytest.raises(AttributeError):
        _ = integrations.nonexistent


@pytest.mark.parametrize("buyer", [" buyer", "buyer ", "\tbuyer", "buyer\n"])
def test_noncanonical_authenticated_buyer_fails_before_application_side_effects(buyer):
    example = load_example()
    cart, manager, ui = Mock(), Mock(), Mock()
    with pytest.raises(ValueError, match="surrounding whitespace"):
        example.build_intent_tools(
            {"user_id": buyer},
            authenticated_user_id=buyer,
            load_authorized_payment=cart,
            manager_factory=manager,
            deliver_approval=ui,
        )
    cart.assert_not_called()
    manager.assert_not_called()
    ui.assert_not_called()
