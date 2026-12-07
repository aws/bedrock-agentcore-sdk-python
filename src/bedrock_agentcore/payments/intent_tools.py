"""Framework-independent payment intent tools bound to an authorized application request."""

import inspect
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ._validation import is_async_callback
from .invocation import PaymentInvocationContext, _required_identifier
from .manager import PaymentError, PaymentManager


@dataclass(frozen=True)
class PaymentIntentTokens:
    """Application-persisted tokens, reused for the same logical payment intent actions."""

    create: str
    approval: str
    cancel: str

    def __post_init__(self) -> None:
        """Reject absent tokens without including values in errors."""
        for name in ("create", "approval", "cancel"):
            _required_identifier(getattr(self, name), f"{name} token")


class PaymentIntentTools:
    """Bind four payment intent operations to trusted inputs for one invocation.

    The application authenticates the user before creating context or clients, loads
    payment details and tokens from trusted storage, and supplies a PaymentManager.
    Application roles and service permissions determine who may perform each action;
    this helper does not grant permissions or register Initiate/Authorize/Capture.

    Approval responses reach only the explicit synchronous deliver_approval callback,
    which must route to this user's authorized UI. Never send that callback's data
    through model messages, tool output, or logs. Async callbacks are not supported.
    """

    def __init__(
        self,
        manager: PaymentManager,
        context: PaymentInvocationContext,
        *,
        payment_connector_id: str,
        capture_strategy: str,
        checkout_details: Mapping[str, Any],
        parent_origin: str,
        tokens: PaymentIntentTokens,
        deliver_approval: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """Snapshot trusted payment details; do not expose these inputs as tool arguments."""
        if not isinstance(context, PaymentInvocationContext):
            raise TypeError("context must be an application-bound PaymentInvocationContext")
        if context.payment_instrument_id is not None or context.payment_session_id is not None:
            raise ValueError("Legacy instrument/session context cannot configure payment intent tools")
        if not isinstance(checkout_details, Mapping):
            raise ValueError("checkout_details must be an application-owned object")
        if not isinstance(tokens, PaymentIntentTokens):
            raise TypeError("tokens must be application-owned PaymentIntentTokens")
        if deliver_approval is not None and (not callable(deliver_approval) or is_async_callback(deliver_approval)):
            raise ValueError("deliver_approval must be a synchronous application callback")
        self._manager = manager
        self._context = context
        self._connector = _required_identifier(payment_connector_id, "payment_connector_id")
        self._strategy = _required_identifier(capture_strategy, "capture_strategy")
        self._checkout_details = deepcopy(dict(checkout_details))
        self._origin = _required_identifier(parent_origin, "parent_origin")
        self._tokens = tokens
        self._deliver = deliver_approval
        self._intent_id = context.payment_intent_id
        self._lock = RLock()

    def _call(self, operation: Callable[..., Dict[str, Any]], **params: Any) -> Dict[str, Any]:
        try:
            return operation(user_id=self._context.user_id, **params)
        except PaymentError as error:
            raise PaymentError("Payment intent request failed.", code=error.code, request_id=error.request_id) from None
        except Exception:
            # Tool frameworks may expose exception text and chains to the model.
            # Do not propagate SDK, transport, callback or arbitrary service details.
            raise PaymentError("Payment intent request failed.") from None

    def _require_intent(self) -> str:
        if self._intent_id is None:
            raise PaymentError("Create a payment intent before using this operation.")
        return self._intent_id

    def _summary(self, intent: Mapping[str, Any]) -> Dict[str, Any]:
        if intent["paymentIntentId"] != self._require_intent():
            raise PaymentError("Payment intent response does not match the bound intent.")
        summary = {key: intent[key] for key in ("paymentIntentId", "status", "buyerApprovalStatus")}
        if "captureStrategy" in intent:
            summary["captureStrategy"] = intent["captureStrategy"]
        if "captures" in intent:
            summary["captures"] = [
                {key: capture[key] for key in ("captureId", "status")} for capture in intent["captures"]
            ]
        return summary

    def create_payment_intent(self) -> Dict[str, Any]:
        """Create an intent from trusted payment details; repeated/resumed calls inspect the same intent."""
        with self._lock:
            if self._intent_id is not None:
                return self.get_payment_intent()
            intent = self._call(
                self._manager.create_payment_intent,
                payment_connector_id=self._connector,
                capture_strategy=self._strategy,
                checkout_details=deepcopy(self._checkout_details),
                client_token=self._tokens.create,
            )
            self._intent_id = intent["paymentIntentId"]
            return self._summary(intent)

    def get_payment_intent(self) -> Dict[str, Any]:
        """Inspect only the bound intent's ID and lifecycle/approval states."""
        with self._lock:
            intent = self._call(self._manager.get_payment_intent, payment_intent_id=self._require_intent())
            return self._summary(intent)

    def cancel_payment_intent(self) -> Dict[str, Any]:
        """Request cancellation for the bound payment intent; the service enforces state rules."""
        with self._lock:
            intent = self._call(
                self._manager.cancel_payment_intent,
                payment_intent_id=self._require_intent(),
                client_token=self._tokens.cancel,
            )
            return self._summary(intent)

    def create_buyer_approval_url(self) -> Dict[str, Any]:
        """Deliver approval to the application's UI; return no URL or callback data."""
        with self._lock:
            if self._deliver is None:
                raise PaymentError("An application UI delivery callback is required.")
            intent_id = self._require_intent()
            approval = self._call(
                self._manager.create_buyer_approval_url,
                payment_intent_id=intent_id,
                parent_origin=self._origin,
                client_token=self._tokens.approval,
            )
            if approval["paymentIntentId"] != intent_id:
                raise PaymentError("Payment intent response does not match the bound intent.")
            try:
                result = self._deliver(deepcopy(approval))
                if inspect.isawaitable(result):
                    if inspect.iscoroutine(result):
                        result.close()
                    raise TypeError("Async UI delivery is not supported")
            except Exception:
                raise PaymentError("Approval delivery failed; retry with the same application token.") from None
            return {"paymentIntentId": intent_id, "approvalUrlDelivered": True}


def _payment_intent_tool_definitions(
    intent_tools: PaymentIntentTools,
) -> List[Tuple[str, str, Callable[[], Dict[str, Any]]]]:
    """Describe the same four invocation-bound operations for each tool framework."""
    return [
        (
            "create_payment_intent",
            "Create the application-selected payment intent, or inspect it if it already exists.",
            intent_tools.create_payment_intent,
        ),
        (
            "get_payment_intent",
            "Inspect the current payment intent's status and approval state.",
            intent_tools.get_payment_intent,
        ),
        (
            "cancel_payment_intent",
            "Request cancellation of the current payment intent.",
            intent_tools.cancel_payment_intent,
        ),
        (
            "create_buyer_approval_url",
            "Ask the application to deliver buyer approval to its UI, without viewing the link.",
            intent_tools.create_buyer_approval_url,
        ),
    ]


def _invoke_payment_intent_tool(
    operation: Callable[[], Dict[str, Any]], arguments: Mapping[str, Any]
) -> Dict[str, Any]:
    """Reject model input before executing a trusted, application-bound operation."""
    if arguments:
        raise PaymentError("Payment intent tools accept no model arguments.")
    return operation()
