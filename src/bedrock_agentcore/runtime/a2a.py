"""A2A protocol support for Bedrock AgentCore Runtime.

Provides Bedrock-specific glue around the official a2a-sdk, handling header
extraction, health checks, and Docker host detection.
"""

import asyncio
import contextvars
import logging
import uuid
from importlib import import_module
from typing import Any, Callable, Optional

from ..config_bundle.baggage import _extract_baggage
from .context import BedrockAgentCoreContext
from .models import (
    _AUTHORIZATION_HEADER_LOWER,
    ACCESS_TOKEN_HEADER,
    AGENTCORE_RUNTIME_URL_ENV,
    AUTHORIZATION_HEADER,
    BAGGAGE_KEY_EXPERIMENT_ARN,
    BAGGAGE_KEY_EXPERIMENT_VARIANT,
    OAUTH2_CALLBACK_URL_HEADER,
    REQUEST_ID_HEADER,
    SESSION_HEADER,
    USER_ID_HEADER,
    WORKLOAD_IDENTITY_CONTEXT_HEADER,
    PingStatus,
    is_forwardable_header,
)
from .tracing import _ensure_baggage_processor_registered, _stamp_current_span
from .utils import extract_sub_from_bearer
from .workload_identity_credentials import (
    _aprepare_workload_identity_credentials,
    _capture_workload_identity_context,
    _install_workload_identity_credentials,
    _read_workload_identity_context,
)

logger = logging.getLogger(__name__)

# The AgentCore Runtime A2A service contract fixes the container port at 9000
# (HTTP is 8080, MCP is 8000). It is not negotiable, so it is only overridable
# via an explicit ``port=`` argument or the protocol-scoped env var below.
A2A_CONTRACT_PORT = 9000
A2A_PORT_ENV = "A2A_PORT"

_CONTEXTVARS_ATTR = "_bedrock_agentcore_contextvars"

_WORKLOAD_IDENTITY_CONTEXT_HEADER_LOWER = WORKLOAD_IDENTITY_CONTEXT_HEADER.lower()


def _check_a2a_sdk() -> None:
    """Raise ImportError with install instructions if a2a-sdk is missing."""
    try:
        import a2a  # noqa: F401
    except ImportError:
        raise ImportError(
            "a2a-sdk is required for A2A protocol support. Install "
            '"bedrock-agentcore[a2a]" for a2a-sdk 0.3 or '
            '"bedrock-agentcore[a2a-v1]" for a2a-sdk 1.x.'
        ) from None


def _is_a2a_v1() -> bool:
    """Return whether the installed a2a-sdk uses the v1 protocol API."""
    try:
        from a2a.types import StreamResponse  # noqa: F401
    except ImportError:
        return False
    return True


def _build_agent_card(executor: Any, url: str) -> Any:
    """Build an AgentCard by introspecting an executor.

    Extracts name/description from ``executor.agent``. Falls back to generic
    defaults for other executors.
    """
    from a2a.types import AgentCapabilities, AgentCard, AgentSkill

    name = "agent"
    description = "A Bedrock AgentCore agent"

    agent = getattr(executor, "agent", None)
    if agent is not None:
        name = getattr(agent, "name", None) or name
        description = getattr(agent, "description", None) or description

    card_kwargs = {
        "name": name,
        "description": description,
        "version": "0.1.0",
        "capabilities": AgentCapabilities(streaming=True),
        "skills": [AgentSkill(id="main", name=name, description=description, tags=["main"])],
        "default_input_modes": ["text"],
        "default_output_modes": ["text"],
    }
    agent_card_type: Any = AgentCard

    if not _is_a2a_v1():
        return agent_card_type(url=url, **card_kwargs)

    from a2a.types import AgentInterface

    return agent_card_type(
        **card_kwargs,
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="1.0",
                url=url,
            )
        ],
    )


def _set_jsonrpc_url(agent_card: Any, url: str) -> None:
    """Set the runtime URL on an AgentCard."""
    if not _is_a2a_v1():
        agent_card.url = url
        return

    from a2a.types import AgentInterface

    for interface in agent_card.supported_interfaces:
        if interface.protocol_binding == "JSONRPC":
            interface.url = url
            return

    agent_card.supported_interfaces.append(
        AgentInterface(
            protocol_binding="JSONRPC",
            protocol_version="1.0",
            url=url,
        )
    )


def build_runtime_url(agent_arn: str, region: Optional[str] = None) -> str:
    """Build the Bedrock AgentCore runtime invocation URL from an agent ARN.

    Args:
        agent_arn: The agent runtime ARN, e.g.
            ``arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/my-agent-abc123``.
        region: AWS region override. If ``None``, extracted from the ARN.

    Returns:
        The full invocation URL with the ARN properly URL-encoded.
    """
    from urllib.parse import quote

    from .._utils.endpoints import _dns_suffix_for_region, validate_region

    if region is None:
        # ARN format: arn:<partition>:bedrock-agentcore:<region>:<account>:runtime/<id>
        parts = agent_arn.split(":")
        if len(parts) >= 4:
            region = parts[3]
        else:
            raise ValueError(f"Cannot extract region from ARN: {agent_arn}")

    validate_region(region)
    encoded_arn = quote(agent_arn, safe="")
    # Derive the partition-correct DNS suffix (e.g. amazonaws.com.cn in aws-cn).
    # Intentionally region-based: this URL is advertised in the agent card, so it
    # must not pick up a process-local BEDROCK_AGENTCORE_DP_ENDPOINT override.
    suffix = _dns_suffix_for_region(region)
    return f"https://bedrock-agentcore.{region}.{suffix}/runtimes/{encoded_arn}/invocations"


class BedrockCallContextBuilder:
    """Extracts Bedrock runtime headers and propagates them into BedrockAgentCoreContext.

    Implements the a2a-sdk ServerCallContextBuilder ABC so the A2A server
    automatically calls ``build()`` on every incoming request.
    """

    def __init__(self) -> None:
        """Initialize BedrockCallContextBuilder and register the baggage span processor."""
        # Register early so the ASGI entry span (POST /invocations) gets stamped.
        _ensure_baggage_processor_registered()
        # Backstop for the install done when the runtime package is imported.
        _install_workload_identity_credentials()

    def build(self, request: Any) -> Any:
        """Build a ServerCallContext from a Starlette Request.

        Args:
            request: A Starlette Request object.

        Returns:
            A ServerCallContext with Bedrock headers stored in ``state``.
        """
        from a2a.server.context import ServerCallContext

        headers = request.headers

        request_id = headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
        session_id = headers.get(SESSION_HEADER)
        BedrockAgentCoreContext.set_request_context(request_id, session_id)
        encrypted_context = _read_workload_identity_context(headers)
        BedrockAgentCoreContext._set_workload_identity_context(encrypted_context)
        _capture_workload_identity_context(encrypted_context, session_id)

        enduser_id = headers.get(USER_ID_HEADER) or extract_sub_from_bearer(
            headers.get(AUTHORIZATION_HEADER) or headers.get(_AUTHORIZATION_HEADER_LOWER)
        )
        BedrockAgentCoreContext.set_enduser_id(enduser_id)
        # Tag the already-started root span too — see tracing.py's module docstring.
        _stamp_current_span("enduser.id", enduser_id)

        workload_access_token = headers.get(ACCESS_TOKEN_HEADER)
        if workload_access_token:
            BedrockAgentCoreContext.set_workload_access_token(workload_access_token)

        oauth2_callback_url = headers.get(OAUTH2_CALLBACK_URL_HEADER)
        if oauth2_callback_url:
            BedrockAgentCoreContext.set_oauth2_callback_url(oauth2_callback_url)

        # Collect forwardable request headers.
        # Authorization is normalised to a canonical key regardless of wire casing
        # (HTTP/2 always lowercases headers; HTTP/1.1 may preserve mixed case).
        # All other headers are checked against the runtime header allowlist rules.
        request_headers: dict[str, str] = {}
        for header_name, header_value in headers.items():
            if header_name.lower() == _AUTHORIZATION_HEADER_LOWER:
                request_headers[AUTHORIZATION_HEADER] = header_value
            elif is_forwardable_header(header_name):
                request_headers[header_name] = header_value
        if request_headers:
            BedrockAgentCoreContext.set_request_headers(request_headers)

        all_baggage: dict = {}
        try:
            all_baggage = _extract_baggage(headers)
        except Exception as e:
            logger.warning(
                "Failed to parse baggage: %s: %s — raw baggage: %r",
                type(e).__name__,
                e,
                headers.get("baggage", ""),
            )
        experiment_arn = next(iter(all_baggage.get(BAGGAGE_KEY_EXPERIMENT_ARN, [])), None)
        experiment_variant = next(iter(all_baggage.get(BAGGAGE_KEY_EXPERIMENT_VARIANT, [])), None)
        BedrockAgentCoreContext.set_routing_experiment(experiment_arn, experiment_variant)
        _ensure_baggage_processor_registered()

        # The workload identity context is read by the SDK above and kept out of
        # the headers exposed to agent code. Matched case-insensitively (HTTP/2
        # always lowercases headers; HTTP/1.1 may preserve mixed case).
        state_headers = {
            name: value for name, value in headers.items() if name.lower() != _WORKLOAD_IDENTITY_CONTEXT_HEADER_LOWER
        }
        state = {
            "headers": state_headers,
            "bedrock_request_id": request_id,
            "request_id": request_id,
            "session_id": session_id,
        }
        if workload_access_token:
            state["workload_access_token"] = workload_access_token
        if oauth2_callback_url:
            state["oauth2_callback_url"] = oauth2_callback_url

        return ServerCallContext(state=state)


# Register as a virtual subclass so isinstance checks pass without
# requiring a2a-sdk to be importable at class-definition time.
try:
    if _is_a2a_v1():
        from a2a.server.routes import ServerCallContextBuilder

        ServerCallContextBuilder.register(BedrockCallContextBuilder)
    else:
        apps_module = import_module("a2a.server.apps")
        apps_module.CallContextBuilder.register(BedrockCallContextBuilder)
except Exception:  # pragma: no cover
    pass


class _ContextvarsSnapshotRequestContextBuilder:
    """Stores the sending request's contextvars privately on each RequestContext.

    a2a-sdk 1.x runs every message of a task in one producer task created by the
    first request, so the executor would otherwise see that request's contextvars.
    Remove with ``_PerMessageContextvarsExecutor`` once a2a-python#1316 is fixed.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def build(self, *args: Any, **kwargs: Any) -> Any:
        request_context = await self._inner.build(*args, **kwargs)
        setattr(request_context, _CONTEXTVARS_ATTR, contextvars.copy_context())
        return request_context


class _PerMessageContextvarsExecutor:
    """Runs the wrapped executor in the contextvars of the request that sent the message."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def execute(self, context: Any, event_queue: Any) -> None:
        snapshot = getattr(context, _CONTEXTVARS_ATTR, None)
        if snapshot is None:
            await self._inner.execute(context, event_queue)
            return
        delattr(context, _CONTEXTVARS_ATTR)
        await snapshot.run(asyncio.create_task, self._inner.execute(context, event_queue))

    async def cancel(self, context: Any, event_queue: Any) -> None:
        await self._inner.cancel(context, event_queue)


class _WorkloadIdentityReadyExecutor:
    """Obtains workload identity credentials, when needed, before the wrapped executor runs.

    If they cannot be obtained in time, the executor does not run and the error is
    raised to the A2A server.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def execute(self, context: Any, event_queue: Any) -> None:
        await _aprepare_workload_identity_credentials()
        await self._inner.execute(context, event_queue)

    async def cancel(self, context: Any, event_queue: Any) -> None:
        await self._inner.cancel(context, event_queue)


def build_a2a_app(
    executor: Any,
    agent_card: Any = None,
    *,
    runtime_url: Optional[str] = None,
    task_store: Any = None,
    context_builder: Any = None,
    ping_handler: Optional[Callable[[], PingStatus]] = None,
) -> Any:
    """Build a Starlette app wired for A2A protocol with Bedrock extras.

    Args:
        executor: An ``AgentExecutor`` that implements the agent logic.
        agent_card: Optional ``a2a.types.AgentCard`` describing the agent.
            If ``None``, one is built automatically by introspecting the executor.
        runtime_url: URL advertised by the agent card. When an explicit card is
            supplied, its JSON-RPC URL is updated when this argument is set.
            Defaults to ``http://localhost:9000/`` for automatically generated
            cards. ``AGENTCORE_RUNTIME_URL`` takes precedence when set.
        task_store: Optional ``TaskStore``; defaults to ``InMemoryTaskStore``.
        context_builder: Optional ``ServerCallContextBuilder``; defaults to
            ``BedrockCallContextBuilder``.
        ping_handler: Optional callback returning a ``PingStatus``.

    Returns:
        A Starlette application.
    """
    import os

    _check_a2a_sdk()

    from a2a.server.request_handlers import DefaultRequestHandler
    from a2a.server.tasks import InMemoryTaskStore
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    runtime_url_override = os.environ.get(AGENTCORE_RUNTIME_URL_ENV) or runtime_url
    advertised_url = runtime_url_override or f"http://localhost:{A2A_CONTRACT_PORT}/"
    is_a2a_v1 = _is_a2a_v1()

    if agent_card is None:
        agent_card = _build_agent_card(executor, advertised_url)
    elif runtime_url_override:
        _set_jsonrpc_url(agent_card, advertised_url)

    if task_store is None:
        task_store = InMemoryTaskStore()
    if context_builder is None:
        context_builder = BedrockCallContextBuilder()

    request_handler_type: Any = DefaultRequestHandler
    if is_a2a_v1:
        from a2a.server.agent_execution import SimpleRequestContextBuilder
        from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes

        http_handler = request_handler_type(
            agent_executor=_PerMessageContextvarsExecutor(_WorkloadIdentityReadyExecutor(executor)),
            task_store=task_store,
            agent_card=agent_card,
            request_context_builder=_ContextvarsSnapshotRequestContextBuilder(
                SimpleRequestContextBuilder(should_populate_referred_tasks=False, task_store=task_store)
            ),
        )
        routes = create_agent_card_routes(agent_card)
        routes.extend(
            create_jsonrpc_routes(
                request_handler=http_handler,
                rpc_url="/",
                context_builder=context_builder,
                enable_v0_3_compat=True,
            )
        )
    else:
        a2a_app_type = import_module("a2a.server.apps").A2AStarletteApplication

        http_handler = request_handler_type(
            agent_executor=_WorkloadIdentityReadyExecutor(executor),
            task_store=task_store,
        )
        a2a_app = a2a_app_type(
            agent_card=agent_card,
            http_handler=http_handler,
            context_builder=context_builder,
        )
        routes = []

    def _handle_ping(request: Any) -> JSONResponse:
        try:
            if ping_handler is not None:
                status = ping_handler()
            else:
                status = PingStatus.HEALTHY
        except Exception:
            logger.exception("Custom ping handler failed, falling back to Healthy")
            status = PingStatus.HEALTHY
        return JSONResponse({"status": status.value})

    app = Starlette(routes=[Route("/ping", _handle_ping, methods=["GET"]), *routes])
    if not is_a2a_v1:
        a2a_app.add_routes_to_app(app)
    return app


def serve_a2a(
    executor: Any,
    agent_card: Any = None,
    *,
    port: Optional[int] = None,
    host: Optional[str] = None,
    task_store: Any = None,
    context_builder: Any = None,
    ping_handler: Optional[Callable[[], PingStatus]] = None,
    **kwargs: Any,
) -> None:
    """Start a Bedrock-compatible A2A server.

    Args:
        executor: An ``AgentExecutor`` that implements the agent logic.
        agent_card: Optional ``a2a.types.AgentCard`` describing the agent.
            If ``None``, one is built automatically by introspecting the executor.
        port: Port to serve on. Defaults to the ``A2A_PORT`` environment
            variable, or 9000 when it is unset. ``PORT`` is deliberately not
            consulted: the AgentCore A2A contract fixes the port at 9000, and
            ``PORT`` is widely set to another protocol's port (8080 for HTTP,
            8000 for MCP) in images shared across runtimes.
        host: Host to bind to; auto-detected if ``None``.
        task_store: Optional ``TaskStore``; defaults to ``InMemoryTaskStore``.
        context_builder: Optional ``ServerCallContextBuilder``; defaults to
            ``BedrockCallContextBuilder``.
        ping_handler: Optional callback returning a ``PingStatus``.
        **kwargs: Additional arguments forwarded to ``uvicorn.run()``.
    """
    import os

    import uvicorn

    resolved_port = port if port is not None else int(os.environ.get(A2A_PORT_ENV, A2A_CONTRACT_PORT))

    if resolved_port != A2A_CONTRACT_PORT:
        logger.warning(
            "A2A server binding port %d, but the AgentCore Runtime A2A service contract "
            "requires %d. Deployed invocations will fail with HTTP 424 (RuntimeClientError) "
            "because the runtime proxies to %d only.",
            resolved_port,
            A2A_CONTRACT_PORT,
            A2A_CONTRACT_PORT,
        )

    app = build_a2a_app(
        executor,
        agent_card,
        runtime_url=f"http://localhost:{resolved_port}/",
        task_store=task_store,
        context_builder=context_builder,
        ping_handler=ping_handler,
    )

    if host is None:
        if os.path.exists("/.dockerenv") or os.environ.get("DOCKER_CONTAINER"):
            host = "0.0.0.0"  # nosec B104 - Container needs this to expose the port
        else:
            host = "127.0.0.1"

    uvicorn_params: dict[str, Any] = {
        "host": host,
        "port": resolved_port,
        "log_level": "info",
    }
    uvicorn_params.update(kwargs)

    uvicorn.run(app, **uvicorn_params)
