"""Execute actual optional-framework tool registrations without a model or AWS calls."""

import json

import pytest

from bedrock_agentcore.payments.integrations.strands import (
    create_payment_intent_tools as strands_tools,
)

from .test_intent_tools import SECRET, make_intent_tools

NAMES = {"create_payment_intent", "get_payment_intent", "cancel_payment_intent", "create_buyer_approval_url"}


def test_actual_strands_tool_schema_and_execution(caplog):
    delivered = []
    intent_tools, manager = make_intent_tools(deliver=delivered.append)
    tools = strands_tools(intent_tools)
    assert {tool.tool_name for tool in tools} == NAMES
    for tool in tools:
        assert tool.tool_spec["inputSchema"]["json"]["properties"] == {}
    by_name = {tool.tool_name: tool for tool in tools}
    by_name["create_payment_intent"]()
    result = by_name["create_buyer_approval_url"]()
    assert result["approvalUrlDelivered"]
    assert SECRET not in json.dumps(result) + caplog.text
    with pytest.raises(TypeError):
        by_name["get_payment_intent"](user_id="injected", payment_intent_id="other")
    assert not manager.get_payment_intent.called
    assert delivered[0]["url"] == SECRET


@pytest.mark.parametrize("factory", [strands_tools])
def test_framework_factories_never_register_settlement_tools(factory):
    intent_tools, _ = make_intent_tools()
    tools = factory(intent_tools)
    assert len(tools) == 4
    assert {getattr(tool, "name", getattr(tool, "tool_name", None)) for tool in tools} == NAMES


@pytest.mark.asyncio
async def test_actual_strands_stream_rejects_injected_fields_without_payment_calls():
    from unittest.mock import Mock

    intent_tools, manager = make_intent_tools(intent_id="intent-buyer-a", deliver=Mock())
    tool = next(tool for tool in strands_tools(intent_tools) if tool.tool_name == "get_payment_intent")
    events = [
        event
        async for event in tool.stream(
            {"toolUseId": "i", "name": tool.tool_name, "input": {"user_id": "injected", "price": SECRET}},
            {"agent": Mock()},
        )
    ]
    assert "accept no model arguments" in str(events)
    assert SECRET not in str(events)
    assert not manager.method_calls


@pytest.mark.asyncio
async def test_actual_strands_stream_safe_success_and_failure():
    from unittest.mock import Mock

    intent_tools, manager = make_intent_tools(intent_id="intent-buyer-a", deliver=Mock())
    tool = next(tool for tool in strands_tools(intent_tools) if tool.tool_name == "get_payment_intent")
    request = {"toolUseId": "i", "name": tool.tool_name, "input": {}}
    success = [event async for event in tool.stream(request, {"agent": Mock()})]
    assert "INITIATED" in str(success) and SECRET not in str(success)
    manager.get_payment_intent.side_effect = RuntimeError(SECRET)
    failure = [event async for event in tool.stream(request, {"agent": Mock()})]
    assert "Payment intent request failed" in str(failure) and SECRET not in str(failure)
