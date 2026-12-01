"""BedrockAgentCore Runtime Package.

This package contains the core runtime components for Bedrock AgentCore applications:
- BedrockAgentCoreApp: Main application class
- RequestContext: HTTP request context
- BedrockAgentCoreContext: Agent identity context

On AgentCore Runtime, importing this package makes AWS SDK credential chains use
execution role credentials decorated with the agent's workload identity. Import
``bedrock_agentcore`` before creating boto3 clients: clients created before the
import keep the execution role credentials.
"""

from bedrock_agentcore._utils.config import WaitConfig

from .agent_core_runtime_client import AgentCoreRuntimeClient
from .app import BedrockAgentCoreApp
from .context import BedrockAgentCoreContext, RequestContext
from .local_endpoint import LocalEndpoint
from .models import HookConfig, PingStatus, WarmupType
from .session_endpoint import (
    InvalidSessionEndpointError,
    SessionEndpointClient,
    SessionEndpointResponse,
    session_endpoint_url,
)
from .shell import (
    AuthMode,
    OAuthAuth,
    PresignedAuth,
    ReconnectConfig,
    ShellChannel,
    ShellFrame,
    ShellFramer,
    ShellSession,
)
from .streaming import iter_events
from .workload_identity_credentials import _install_workload_identity_credentials

# Inert until a request carries a workload identity context; does nothing outside AgentCore Runtime.
# Must run before boto3 clients are created: clients created earlier keep the execution role
# credentials, and a warning lists them once the first workload identity context arrives.
_install_workload_identity_credentials()

__all__ = [
    "WaitConfig",
    "AgentCoreRuntimeClient",
    "AGUIApp",
    "AuthMode",
    "BedrockAgentCoreApp",
    "BedrockCallContextBuilder",
    "BedrockAgentCoreContext",
    "InvalidSessionEndpointError",
    "OAuthAuth",
    "PresignedAuth",
    "ReconnectConfig",
    "RequestContext",
    "PingStatus",
    "WarmupType",
    "HookConfig",
    "SessionEndpointClient",
    "SessionEndpointResponse",
    "LocalEndpoint",
    "session_endpoint_url",
    "iter_events",
    "ShellChannel",
    "ShellFrame",
    "ShellFramer",
    "ShellSession",
    "build_a2a_app",
    "build_ag_ui_app",
    "build_runtime_url",
    "serve_a2a",
    "serve_ag_ui",
]


def __getattr__(name: str):
    """Lazy imports for A2A and AG-UI symbols so optional dependencies are not required at import time."""
    _a2a_exports = {"BedrockCallContextBuilder", "build_a2a_app", "build_runtime_url", "serve_a2a"}
    if name in _a2a_exports:
        from . import a2a as _a2a_module

        return getattr(_a2a_module, name)

    _ag_ui_exports = {"AGUIApp", "build_ag_ui_app", "serve_ag_ui"}
    if name in _ag_ui_exports:
        from . import ag_ui as _ag_ui_module

        return getattr(_ag_ui_module, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
