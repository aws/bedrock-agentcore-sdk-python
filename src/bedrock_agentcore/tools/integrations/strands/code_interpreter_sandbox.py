"""Strands ``Sandbox`` backed by an AgentCore Code Interpreter session."""

import asyncio
import logging
import re
import shlex
import threading
import uuid
from collections.abc import AsyncGenerator
from types import TracebackType
from typing import Any, Optional

from botocore.exceptions import ClientError

try:
    from strands.sandbox import ExecutionResult, PosixShellSandbox, StreamChunk
    from strands.sandbox.errors import SandboxAbortError, SandboxTimeoutError
    from strands.sandbox.posix_shell import build_shell_env_prefix
    from strands.types.tools import AgentTool
    from strands.vended_tools import make_edit, make_read, make_shell, make_write
except ImportError as e:  # pragma: no cover - exercised only without the extra installed
    raise ImportError(
        "AgentCoreCodeInterpreterSandbox requires strands-agents>=1.66.0. "
        "Install it with: pip install 'bedrock-agentcore[strands-agents]'"
    ) from e

from ...code_interpreter_client import DEFAULT_IDENTIFIER, DEFAULT_TIMEOUT, CodeInterpreter

logger = logging.getLogger(__name__)

_LANGUAGES = {"python", "javascript", "typescript"}  # executeCode's ProgrammingLanguage enum
_ALIASES = {"python3": "python", "node": "javascript"}  # interpreter names used in Strands' Sandbox docs

_INACTIVE_SESSION = re.compile(r"session \S+ is not active")

_CANCEL_POLL_INTERVAL = 0.05


def _is_inactive_session_error(error: Optional[BaseException]) -> bool:
    if not isinstance(error, ClientError):
        return False
    details = error.response.get("Error") or {}

    return details.get("Code") == "ValidationException" and bool(
        _INACTIVE_SESSION.search(str(details.get("Message") or ""))
    )


async def _wait_for_cancel(cancel_signal: threading.Event) -> None:
    while not cancel_signal.is_set():
        await asyncio.sleep(_CANCEL_POLL_INTERVAL)


def _to_execution_result(results: list[dict[str, Any]]) -> ExecutionResult:
    stdout, stderr, exit_code = "", "", 0
    for result in results:
        structured = result.get("structuredContent") or {}
        stdout += structured.get("stdout") or ""
        stderr += structured.get("stderr") or ""
        code = structured.get("exitCode")
        exit_code = int(code) if code is not None else (1 if result.get("isError") else exit_code)

    return ExecutionResult(exit_code=exit_code, stdout=stdout, stderr=stderr)


class AgentCoreCodeInterpreterSandbox(PosixShellSandbox):
    """A Strands sandbox that runs commands, code, and file I/O in an AgentCore Code Interpreter session.

    The Code Interpreter session is started lazily on first use (or explicitly via :meth:`start`)
    and is shared by every tool of the agent, so files written by one tool are visible to others.
    Call :meth:`stop` (or use ``async with``) to release the session; otherwise it expires after
    ``session_ttl_seconds``. The sandbox owns the client's session, including one that was already
    active when the sandbox was created: :meth:`stop` stops it.
    """

    def __init__(
        self,
        client: CodeInterpreter,
        *,
        identifier: str = DEFAULT_IDENTIFIER,
        session_ttl_seconds: int = DEFAULT_TIMEOUT,
    ) -> None:
        """Initialize the sandbox.

        Args:
            client: The Code Interpreter client. If it already has an active session, the sandbox uses it
                and stops it on :meth:`stop`.
            identifier: Code Interpreter identifier, either the system interpreter
                (``aws.codeinterpreter.v1``) or a custom interpreter ID.
            session_ttl_seconds: How long the session lives, in seconds, regardless of activity
                (default 900, max 28800). An expired session is replaced on the next call.
        """
        self.client = client
        self.identifier = identifier
        self.session_ttl_seconds = session_ttl_seconds
        self._start_lock = asyncio.Lock()

    async def start(self) -> str:
        """Start the Code Interpreter session if one is not already active.

        Returns:
            The active session ID.
        """
        return await self._ensure_session()

    async def _ensure_session(self, stale_session_id: Optional[str] = None) -> str:
        async with self._start_lock:
            if not self.client.session_id or self.client.session_id == stale_session_id:
                await self._start_session()
            return str(self.client.session_id)

    async def _start_session(self) -> None:
        await asyncio.to_thread(
            self.client.start,
            identifier=self.identifier,
            session_timeout_seconds=self.session_ttl_seconds,
        )

    async def stop(self) -> None:
        """Stop the Code Interpreter session if one is active."""
        async with self._start_lock:
            await asyncio.to_thread(self.client.stop)

    async def __aenter__(self) -> "AgentCoreCodeInterpreterSandbox":
        """Start the session on entering an ``async with`` block."""
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        """Stop the session on leaving an ``async with`` block."""
        await self.stop()

    async def _invoke_in_session(
        self,
        method: str,
        arguments: dict[str, Any],
        timeout: Optional[float] = None,
        cancel_signal: Optional[threading.Event] = None,
    ) -> list[dict[str, Any]]:
        session_id = await self._ensure_session()
        try:
            return await self._invoke(method, arguments, timeout, cancel_signal)
        except OSError as e:
            if not _is_inactive_session_error(e.__cause__):
                raise
            logger.warning("Code Interpreter session %s is no longer active; starting a new one", session_id)
            await self._ensure_session(stale_session_id=session_id)

            return await self._invoke(method, arguments, timeout, cancel_signal)

    async def _invoke(
        self,
        method: str,
        arguments: dict[str, Any],
        timeout: Optional[float],
        cancel_signal: Optional[threading.Event],
    ) -> list[dict[str, Any]]:
        if cancel_signal is not None and cancel_signal.is_set():
            raise SandboxAbortError()

        call = asyncio.ensure_future(asyncio.to_thread(self._invoke_blocking, method, arguments))
        waiters: set[asyncio.Future[Any]] = {call}
        if cancel_signal is not None:
            waiters.add(asyncio.ensure_future(_wait_for_cancel(cancel_signal)))

        try:
            done, _ = await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()

        if call in done:
            try:
                return call.result()
            except ClientError as e:
                raise OSError(f"Code Interpreter {method} failed: {e}") from e
        if done:
            raise SandboxAbortError()

        raise SandboxTimeoutError(timeout)

    def _invoke_blocking(self, method: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        results = []
        for event in self.client.invoke(method, arguments).get("stream") or []:
            for key, value in event.items():
                if key.endswith("Exception"):
                    raise OSError(f"Code Interpreter {method} failed: {key}: {(value or {}).get('message', '')}")
            if "result" in event:
                results.append(event["result"])
        return results

    async def execute_streaming(
        self,
        command: str,
        *,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        cancel_signal: Optional[threading.Event] = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        """Execute a shell command in the Code Interpreter session via ``executeCommand``.

        With a ``timeout``, the command also runs under ``timeout -k 1``, so the sandbox ends it.

        Args:
            command: The shell command to execute.
            timeout: Maximum execution time in seconds. ``None`` means no timeout.
            cwd: Working directory for this command.
            env: Environment variables to export for this command.
            cancel_signal: Stops waiting for the command when set. The command itself keeps running
                until its ``timeout`` or the end of the session.
            **kwargs: Additional keyword arguments for forward compatibility.

        Yields:
            A single :class:`ExecutionResult` once execution completes.

        Raises:
            ValueError: If an environment variable name is invalid.
            SandboxTimeoutError: If execution exceeds ``timeout`` seconds.
            SandboxAbortError: If ``cancel_signal`` is set before execution completes.
            OSError: If the Code Interpreter call fails.
        """
        prefix = build_shell_env_prefix(env)
        if cwd is not None:
            prefix = f"cd {shlex.quote(cwd)} && {prefix}"

        command = prefix + command
        if timeout is not None:
            command = f"timeout -k 1 {timeout} sh -c {shlex.quote(command)}"

        results = await self._invoke_in_session("executeCommand", {"command": command}, timeout, cancel_signal)
        yield _to_execution_result(results)

    async def execute_code_streaming(
        self,
        code: str,
        language: str,
        *,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        cancel_signal: Optional[threading.Event] = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        """Execute source code in the Code Interpreter session.

        Code runs via ``executeCode`` in the interpreter's persistent context. Use :meth:`execute`
        for other interpreters or a custom working directory or environment.

        Args:
            code: The source code to execute.
            language: ``python``, ``javascript``, or ``typescript``; ``python3`` and ``node`` are aliases.
            timeout: Maximum execution time in seconds. ``None`` means no timeout.
            cwd: Not supported by ``executeCode``; must be ``None``.
            env: Not supported by ``executeCode``; must be empty.
            cancel_signal: Stops waiting for the code when set. The code itself keeps running until
                the end of the session.
            **kwargs: Additional keyword arguments. ``clear_context=True`` resets the native
                execution context before running.

        Yields:
            A single :class:`ExecutionResult` once execution completes.

        Raises:
            ValueError: If ``language`` is not supported, or ``cwd`` or ``env`` is given.
            SandboxTimeoutError: If execution exceeds ``timeout`` seconds.
            SandboxAbortError: If ``cancel_signal`` is set before execution completes.
            OSError: If the Code Interpreter call fails.
        """
        language = _ALIASES.get(language, language)
        if language not in _LANGUAGES:
            supported = ", ".join(sorted(_LANGUAGES | _ALIASES.keys()))
            raise ValueError(f"Unsupported language: {language!r}. Supported: {supported}")
        if cwd is not None or env:
            raise ValueError("executeCode does not support cwd or env. Use execute() instead.")

        arguments = {
            "code": code,
            "language": language,
            "clearContext": bool(kwargs.get("clear_context", False)),
        }
        yield _to_execution_result(await self._invoke_in_session("executeCode", arguments, timeout, cancel_signal))

    async def write_file(self, path: str, content: bytes, **kwargs: Any) -> None:
        """Write raw bytes to a file in the session.

        ``writeFiles`` rejects absolute paths and ``..``, and shell commands are limited to 128 KiB, so the
        content is uploaded with ``writeFiles`` to a relative staging file and then moved into place.

        Args:
            path: Path to the file to write. Parent directories are created.
            content: The content to write.
            **kwargs: Additional keyword arguments for forward compatibility.

        Raises:
            OSError: If the file cannot be written.
        """
        staged = f".sandbox-upload-{uuid.uuid4().hex}"
        for result in await self._invoke_in_session("writeFiles", {"content": [{"path": staged, "blob": content}]}):
            if result.get("isError"):
                raise OSError(f"Failed to write file {path}: {result.get('content')}")

        quoted = shlex.quote(path)
        move = f'mkdir -p "$(dirname {quoted})" && mv {staged} {quoted} || {{ rm -f {staged}; exit 1; }}'
        moved = await self.execute(move)
        if moved.exit_code != 0:
            raise OSError(f"Failed to write file {path}: {moved.stderr}")

    def get_tools(self) -> list[AgentTool]:
        """Default sandbox-compatible tools auto-registered with this sandbox.

        Returns:
            ``sandbox_read``, ``sandbox_write``, ``sandbox_edit``, and ``sandbox_shell`` tools bound to
            this sandbox.
        """
        return [
            make_read(sandbox=self, name="sandbox_read"),
            make_write(sandbox=self, name="sandbox_write"),
            make_edit(sandbox=self, name="sandbox_edit"),
            make_shell(sandbox=self, name="sandbox_shell"),
        ]
