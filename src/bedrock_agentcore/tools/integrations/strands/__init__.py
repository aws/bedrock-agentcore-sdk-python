"""Strands Agents tools for AgentCore. Requires ``bedrock-agentcore[strands-agents-browser]``."""

try:
    import strands  # noqa: F401
except ImportError as e:
    raise ImportError(
        "strands-agents is not installed. Run: pip install 'bedrock-agentcore[strands-agents-browser]'"
    ) from e

from .browser import BrowserTools

__all__ = ["BrowserTools"]
