"""Strands tools for invocation-bound payment intents, without settlement hooks."""

from typing import Any, Callable, Dict, List

from strands import tool
from strands.types.tools import ToolContext

from ...intent_tools import PaymentIntentTools, _invoke_payment_intent_tool, _payment_intent_tool_definitions


def _wrap_tool(name: str, description: str, operation: Callable[[], Dict[str, Any]]) -> Any:
    def invoke(tool_context: ToolContext = None) -> Dict[str, Any]:
        arguments = tool_context.tool_use.get("input", {}) if tool_context is not None else {}
        return _invoke_payment_intent_tool(operation, arguments)

    invoke.__name__ = name
    invoke.__doc__ = description
    return tool(
        context=True, inputSchema={"json": {"type": "object", "properties": {}, "additionalProperties": False}}
    )(invoke)


def create_payment_intent_tools(intent_tools: PaymentIntentTools) -> List[Any]:
    """Return four bound tools for Agent(tools=...); create fresh tools per invocation."""
    return [_wrap_tool(*definition) for definition in _payment_intent_tool_definitions(intent_tools)]
