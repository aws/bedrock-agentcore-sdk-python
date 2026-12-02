"""Tests for OpenAIConverseConverter."""

import json
import logging

import pytest
from strands.types.session import SessionMessage

from bedrock_agentcore.memory.integrations.strands.converters import OpenAIConverseConverter


def test_tool_result_message_serializes_as_openai_tool_role():
    """toolResult messages should be saved with role='tool' for STM."""
    msg = SessionMessage(
        message={
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_123",
                        "content": [{"text": "72°F and sunny"}],
                        "status": "success",
                    }
                }
            ],
        },
        message_id=5,
    )

    result = OpenAIConverseConverter.message_to_payload(msg)

    assert len(result) == 1
    payload_json, role = result[0]
    assert role == "tool"

    payload = json.loads(payload_json)
    assert payload["role"] == "tool"
    assert payload["tool_call_id"] == "call_123"
    assert payload["content"] == "72°F and sunny"


def test_openai_tool_role_deserializes_to_strands_user_tool_result_message():
    """OpenAI role='tool' should restore as Strands toolResult content on user role."""
    events = [
        {
            "payload": [
                {
                    "conversational": {
                        "content": {
                            "text": json.dumps(
                                {
                                    "role": "tool",
                                    "tool_call_id": "call_321",
                                    "content": "done",
                                    "status": "success",
                                }
                            )
                        }
                    }
                }
            ]
        }
    ]

    messages = OpenAIConverseConverter.events_to_messages(events)
    assert len(messages) == 1
    assert messages[0].message["role"] == "user"
    assert messages[0].message["content"][0]["toolResult"]["toolUseId"] == "call_321"


def test_reasoning_content_round_trips_in_openai_converter():
    """reasoningContent blocks should be preserved via storage extension field."""
    msg = SessionMessage(
        message={
            "role": "assistant",
            "content": [
                {"text": "answer"},
                {"reasoningContent": {"reasoningText": {"text": "chain", "signature": "abc"}}},
            ],
        },
        message_id=6,
    )

    payload_json, _ = OpenAIConverseConverter.message_to_payload(msg)[0]
    payload = json.loads(payload_json)
    assert "_strands_reasoning_content" in payload

    events = [{"payload": [{"conversational": {"content": {"text": payload_json}}}]}]
    restored = OpenAIConverseConverter.events_to_messages(events)
    assert len(restored) == 1
    restored_content = restored[0].message["content"]
    assert any("reasoningContent" in block for block in restored_content)


def test_redacted_reasoning_bytes_round_trip_in_openai_converter():
    msg = SessionMessage(
        message={
            "role": "assistant",
            "content": [
                {"reasoningContent": {"redactedContent": b"rsn_abc"}},
                {"text": "208"},
            ],
        },
        message_id=8,
    )

    payload_json, _ = OpenAIConverseConverter.message_to_payload(msg)[0]
    events = [{"payload": [{"conversational": {"content": {"text": payload_json}}}]}]
    restored = OpenAIConverseConverter.events_to_messages(events)

    assert restored[0].message["content"] == [
        {"reasoningContent": {"redactedContent": b"rsn_abc"}},
        {"text": "208"},
    ]


def test_openai_converter_round_trips_from_blob_payload():
    msg = SessionMessage(
        message={
            "role": "assistant",
            "content": [
                {"text": "hello from blob"},
                {"reasoningContent": {"reasoningText": {"text": "trace", "signature": "sig"}}},
            ],
        },
        message_id=7,
    )

    payload_json, role = OpenAIConverseConverter.message_to_payload(msg)[0]
    events = [{"payload": [{"blob": json.dumps((payload_json, role))}]}]

    restored = OpenAIConverseConverter.events_to_messages(events)
    assert len(restored) == 1
    assert restored[0].message["role"] == "assistant"
    assert any(block.get("text") == "hello from blob" for block in restored[0].message["content"])
    assert any("reasoningContent" in block for block in restored[0].message["content"])


def test_openai_converter_returns_empty_for_empty_or_none_text_content():
    empty_msg = SessionMessage(message={"role": "assistant", "content": []}, message_id=8)
    none_msg = SessionMessage(message={"role": "assistant", "content": [{"text": None}]}, message_id=9)

    assert OpenAIConverseConverter.message_to_payload(empty_msg) == []
    assert OpenAIConverseConverter.message_to_payload(none_msg) == []


def test_openai_converter_detects_oversized_payload():
    oversized_payload = ("x" * 100000, "assistant")
    assert OpenAIConverseConverter.exceeds_conversational_limit(oversized_payload) is True


def _stored_openai_event(role, text):
    return {
        "payload": [
            {
                "conversational": {
                    "role": role.upper(),
                    "content": {"text": json.dumps({"role": role, "content": text})},
                }
            }
        ]
    }


@pytest.mark.parametrize(
    "poison_event",
    [
        # A dict blob (the shape in AgentCoreMemoryClient.create_blob_event's docstring example):
        # json.loads raises TypeError, previously escaping events_to_messages (issue #751).
        pytest.param({"payload": [{"blob": {"note": "x"}}]}, id="dict-blob"),
        # A JSON list of length 2 whose first element is not a string:
        # json.loads(blob_data[0]) raises TypeError, previously escaping (issue #751).
        pytest.param({"payload": [{"blob": "[3, 4]"}]}, id="non-message-blob"),
        # Deeply nested conversational text: json.loads raises RecursionError,
        # previously escaping (issue #751).
        pytest.param(
            {
                "payload": [
                    {
                        "conversational": {
                            "role": "USER",
                            "content": {"text": "[" * 100000 + "]" * 100000},
                        }
                    }
                ]
            },
            id="deeply-nested-conversational",
        ),
    ],
)
def test_openai_converter_skips_unparseable_event_and_restores_the_rest(poison_event):
    history = [_stored_openai_event("assistant", "hi there"), _stored_openai_event("user", "hello")]
    events = [poison_event] + history

    restored = OpenAIConverseConverter.events_to_messages(events)

    assert len(restored) == 2
    assert [m.message["content"][0]["text"] for m in restored] == ["hello", "hi there"]


def test_openai_converter_skips_unparseable_blob_without_logging_its_content(caplog):
    event = {"eventId": "evt-123", "payload": [{"blob": {"note": "secret-part"}}]}

    with caplog.at_level(logging.ERROR):
        restored = OpenAIConverseConverter.events_to_messages([event])

    assert restored == []
    assert "evt-123" in caplog.text
    assert "secret-part" not in caplog.text
