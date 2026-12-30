import threading
import time
from unittest.mock import create_autospec

import pytest
from botocore.exceptions import ClientError
from strands.sandbox import ExecutionResult
from strands.sandbox.errors import SandboxAbortError, SandboxTimeoutError

from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter
from bedrock_agentcore.tools.integrations.strands import AgentCoreCodeInterpreterSandbox

INACTIVE = ClientError(
    {"Error": {"Code": "ValidationException", "Message": "Code interpreter session sess-1 is not active"}}, "Invoke"
)


def _response(stdout="", stderr="", exit_code=0):
    return {"stream": [{"result": {"structuredContent": {"stdout": stdout, "stderr": stderr, "exitCode": exit_code}}}]}


def _slow_response(*args):
    time.sleep(0.2)
    return _response()


@pytest.fixture
def client():
    client = create_autospec(CodeInterpreter, instance=True)
    client.session_id = None
    session_ids = iter(["sess-1", "sess-2"])
    client.start.side_effect = lambda **kwargs: setattr(client, "session_id", next(session_ids))
    return client


@pytest.fixture
def sandbox(client):
    return AgentCoreCodeInterpreterSandbox(client)


async def _run(stream):
    return [chunk async for chunk in stream]


async def test_execute_streaming(sandbox, client):
    client.invoke.return_value = _response(stdout="out", stderr="err", exit_code=3)

    chunks = await _run(sandbox.execute_streaming("pwd", cwd="/tmp/my dir", env={"FOO": "a b"}))

    assert chunks == [ExecutionResult(exit_code=3, stdout="out", stderr="err")]
    client.invoke.assert_called_once_with("executeCommand", {"command": "cd '/tmp/my dir' && export FOO='a b' && pwd"})


@pytest.mark.parametrize(
    "invoke, timeout, error",
    [
        ({"side_effect": _slow_response}, 0.05, SandboxTimeoutError),
        (
            {"return_value": {"stream": [{"throttlingException": {"message": "slow down"}}]}},
            None,
            OSError,
        ),
        (
            {"side_effect": ClientError({"Error": {"Code": "ValidationException", "Message": "bad"}}, "Invoke")},
            None,
            OSError,
        ),
    ],
)
async def test_execute_streaming_errors(sandbox, client, invoke, timeout, error):
    client.invoke.configure_mock(**invoke)

    with pytest.raises(error):
        await _run(sandbox.execute_streaming("ls", timeout=timeout))


async def test_execute_streaming_aborts_when_cancel_signal_is_set_during_call(sandbox, client):
    cancel_signal = threading.Event()

    def invoke(*args):
        cancel_signal.set()
        return _slow_response()

    client.invoke.side_effect = invoke

    with pytest.raises(SandboxAbortError):
        await _run(sandbox.execute_streaming("sleep 10", cancel_signal=cancel_signal))


async def test_execute_streaming_does_not_invoke_when_cancel_signal_is_already_set(sandbox, client):
    cancel_signal = threading.Event()
    cancel_signal.set()

    with pytest.raises(SandboxAbortError):
        await _run(sandbox.execute_streaming("ls", cancel_signal=cancel_signal))

    client.invoke.assert_not_called()


async def test_execute_streaming_replaces_inactive_session(sandbox, client):
    client.invoke.side_effect = [INACTIVE, _response(stdout="ok")]

    chunks = await _run(sandbox.execute_streaming("echo ok"))

    assert chunks == [ExecutionResult(exit_code=0, stdout="ok", stderr="")]
    assert client.session_id == "sess-2"


async def test_execute_code_streaming(sandbox, client):
    client.invoke.return_value = _response(stdout="1")

    chunks = await _run(sandbox.execute_code_streaming("print(1)", "python3", clear_context=True))

    assert chunks == [ExecutionResult(exit_code=0, stdout="1", stderr="")]
    client.invoke.assert_called_once_with(
        "executeCode", {"code": "print(1)", "language": "python", "clearContext": True}
    )


@pytest.mark.parametrize(
    "language, kwargs",
    [("bash", {}), ("python", {"cwd": "/tmp"}), ("python", {"env": {"A": "1"}})],
)
async def test_execute_code_streaming_rejects_unsupported_input(sandbox, client, language, kwargs):
    with pytest.raises(ValueError):
        await _run(sandbox.execute_code_streaming("x", language, **kwargs))

    client.invoke.assert_not_called()
