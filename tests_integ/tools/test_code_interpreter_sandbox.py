"""Integration tests for the Strands AgentCoreCodeInterpreterSandbox.

Run with:
    uv run pytest tests_integ/tools/test_code_interpreter_sandbox.py -xvs
"""

import asyncio
import os

import pytest
from strands.sandbox.errors import SandboxTimeoutError

from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter
from bedrock_agentcore.tools.integrations.strands import AgentCoreCodeInterpreterSandbox

pytestmark = pytest.mark.integration


@pytest.fixture
async def sandbox():
    region = os.environ.get("BEDROCK_TEST_REGION", "us-west-2")
    async with AgentCoreCodeInterpreterSandbox(CodeInterpreter(region)) as sandbox:
        yield sandbox


@pytest.mark.parametrize(
    "command, kwargs, expected_output, expected_exit_code",
    [
        ("echo out && echo err >&2 && exit 3", {}, ["out", "err"], 3),
        (
            'echo "$GREETING" && pwd',
            {"cwd": "/tmp", "env": {"GREETING": "it's a 'test'"}},
            ["it's a 'test'", "/tmp"],
            0,
        ),
    ],
)
async def test_execute(sandbox, command, kwargs, expected_output, expected_exit_code):
    result = await sandbox.execute(command, **kwargs)

    assert result.exit_code == expected_exit_code
    for text in expected_output:
        assert text in result.stdout + result.stderr


@pytest.mark.parametrize("clear_context, expected", [(False, "42"), (True, "1")])
async def test_execute_code(sandbox, clear_context, expected):
    await sandbox.execute_code("x = 41", "python3")
    result = await sandbox.execute_code('print(globals().get("x", 0) + 1)', "python3", clear_context=clear_context)

    assert result.stdout.strip() == expected


async def test_write_file_round_trip(sandbox):
    payload = os.urandom(2 * 1024 * 1024)
    await sandbox.write_file("/tmp/sandbox_integ/../sandbox_integ.bin", payload)

    assert await sandbox.read_file("/tmp/sandbox_integ.bin") == payload


async def test_execute_timeout_kills_command(sandbox):
    with pytest.raises(SandboxTimeoutError):
        await sandbox.execute("sleep 2 && touch timeout_marker", timeout=1)

    result = await sandbox.execute("sleep 3; test -e timeout_marker")

    assert result.exit_code == 1


async def test_replaces_stopped_session(sandbox):
    stale = await sandbox.start()
    await asyncio.to_thread(sandbox.client.stop)
    sandbox.client.session_id, sandbox.client.identifier = stale, sandbox.identifier
    result = await sandbox.execute("echo back")

    assert result.stdout.strip() == "back"
    assert sandbox.client.session_id != stale
