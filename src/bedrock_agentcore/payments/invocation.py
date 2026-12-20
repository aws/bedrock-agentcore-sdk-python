"""Application-owned identity binding for CLI payment invocation payloads."""

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Mapping, Optional

if TYPE_CHECKING:
    from .integrations.config import AgentCorePaymentsPluginConfig


def _required_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


@dataclass(frozen=True)
class PaymentInvocationContext:
    """Request-local payment identifiers, bound to an application-authorized buyer.

    Use from_payload after authenticating the application request. Runtime headers,
    model arguments, and the JSON body are not independent proof of buyer identity.
    """

    user_id: str
    payment_intent_id: Optional[str] = None
    payment_instrument_id: Optional[str] = None
    payment_session_id: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate identifiers without normalizing or logging their values."""
        buyer = _required_identifier(self.user_id, "user_id")
        if buyer != buyer.strip():
            raise ValueError("Payment buyer must not contain surrounding whitespace")
        for name in ("payment_intent_id", "payment_instrument_id", "payment_session_id"):
            value = getattr(self, name)
            if value is not None:
                _required_identifier(value, name)
        if self.payment_intent_id is not None and (
            self.payment_instrument_id is not None or self.payment_session_id is not None
        ):
            raise ValueError("Intent context cannot include an instrument or session")

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], *, authenticated_user_id: str) -> "PaymentInvocationContext":
        """Bind the exact CLI JSON keys to a separately authorized buyer.

        The application must obtain authenticated_user_id from verified application
        authentication or an explicit authorization mapping, never from payload or
        an arbitrary Runtime user header. Unrelated payload fields are ignored.
        Buyer identifiers with surrounding whitespace are rejected so the SDK
        cannot normalize an authenticated buyer into a different service identity.
        An omitted body user_id uses the independently authenticated buyer. Explicit
        null/blank payment fields are invalid; omitted payment identifiers stay unset.
        """
        buyer = _required_identifier(authenticated_user_id, "authenticated_user_id")
        if not isinstance(payload, Mapping):
            raise ValueError("Payment invocation payload must be a JSON object")
        if "user_id" in payload:
            requested = _required_identifier(payload["user_id"], "user_id")
            if requested != buyer:
                raise ValueError("Payment buyer does not match the application-authorized identity")
        identifiers = {}
        for name in ("payment_intent_id", "payment_instrument_id", "payment_session_id"):
            if name in payload:
                identifiers[name] = _required_identifier(payload[name], name)
        return cls(user_id=buyer, **identifiers)

    def legacy_config(self, template: "AgentCorePaymentsPluginConfig") -> "AgentCorePaymentsPluginConfig":
        """Make a fresh legacy Strands/LangGraph config without changing its template.

        Both frameworks use the same configuration class. Collection containers are
        copied; application handler and callback instances retain their identity.
        Request IDs replace template IDs, including clearing omitted IDs.
        Existing 402, policy, authentication and auto-session settings are preserved.
        Create a fresh plugin/middleware from this copy for each invocation.
        """
        from .integrations.config import AgentCorePaymentsPluginConfig

        if not isinstance(template, AgentCorePaymentsPluginConfig):
            raise TypeError("template must be a payments integration configuration")
        if self.payment_intent_id is not None:
            raise ValueError("Payment intent context cannot configure legacy 402 payments")
        if template.user_id is not None and template.user_id != self.user_id:
            raise ValueError("Configured buyer does not match the application-authorized identity")
        changes = {
            field.name: value.copy()
            for field in fields(template)
            if isinstance(value := getattr(template, field.name), (dict, list, set))
        }
        changes.update(
            user_id=self.user_id,
            payment_instrument_id=self.payment_instrument_id,
            payment_session_id=self.payment_session_id,
        )
        return replace(template, **changes)
