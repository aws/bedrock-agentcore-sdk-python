"""Payment integrations; framework dependencies are loaded only when requested."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .strands import AgentCorePaymentsPlugin

__all__ = ["AgentCorePaymentsPlugin"]


def __getattr__(name: str):
    """Preserve the legacy plugin export without importing optional Strands eagerly."""
    if name == "AgentCorePaymentsPlugin":
        from .strands import AgentCorePaymentsPlugin

        return AgentCorePaymentsPlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
