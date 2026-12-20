"""Typed merchant checkout contracts, using the service's response field names.

Money is represented by decimal strings. These types describe the target contract;
they do not replace generated client validation or deployed provider capabilities.
"""

from datetime import datetime
from typing import Any, Dict, List

from typing_extensions import NotRequired, TypedDict


class PaymentIntentAmount(TypedDict):
    """Decimal money amount in USD or EUR; never convert through binary floats."""

    value: str
    currency: str


class Merchant(TypedDict):
    """The checkout payee, supplied from trusted application data."""

    name: str
    website: NotRequired[str]


class PaymentLineItem(TypedDict):
    """A quantity and its unit price, not its extended line total."""

    sku: str
    quantity: int
    amount: PaymentIntentAmount


class PaymentIntentAmountBreakdown(TypedDict, total=False):
    """Optional non-item amounts; service validates checkout arithmetic."""

    shipping: PaymentIntentAmount
    tax: PaymentIntentAmount
    discount: PaymentIntentAmount


class PaymentIntentCheckoutDetails(TypedDict):
    """Checkout data preserved without currency or arithmetic normalization."""

    totalAmount: PaymentIntentAmount
    merchant: Merchant
    lineItems: NotRequired[List[PaymentLineItem]]
    amountBreakdown: NotRequired[PaymentIntentAmountBreakdown]
    amountMode: NotRequired[str]
    returnUrl: NotRequired[str]
    referenceId: NotRequired[str]


class Capture(TypedDict):
    """One capture; CAPTURE_PENDING does not mean settlement."""

    captureId: str
    captureAmount: PaymentIntentAmount
    status: str
    createdAt: datetime
    updatedAt: datetime
    partnerCaptureReference: NotRequired[str]


class PaymentIntent(TypedDict):
    """An immutable checkout version and its current payment/approval states."""

    paymentIntentId: str
    paymentManagerArn: str
    version: int
    buyerApprovalStatus: str
    paymentConnectorId: str
    checkoutDetails: PaymentIntentCheckoutDetails
    status: str
    createdAt: datetime
    updatedAt: datetime
    captureStrategy: NotRequired[str]
    authorizedAmount: NotRequired[PaymentIntentAmount]
    capturedAmount: NotRequired[PaymentIntentAmount]
    partnerIntentReference: NotRequired[str]
    partnerAuthorizationReference: NotRequired[str]
    captures: NotRequired[List[Capture]]


class BuyerApprovalUrlResult(TypedDict):
    """Sensitive URL for UI delivery; agents must never open or redeem it."""

    paymentIntentId: str
    paymentIntentVersion: int
    buyerApprovalUrl: str
    expiresAt: datetime
    ResponseMetadata: NotRequired[Dict[str, Any]]


class InitiatePaymentIntentResult(TypedDict):
    """Partner response; structured document data stays in its original shape."""

    paymentManagerArn: str
    paymentConnectorId: str
    paymentIntentId: str
    partnerIntentReference: str
    partnerIntentData: Any
    ResponseMetadata: NotRequired[Dict[str, Any]]


class AuthorizePaymentIntentResult(TypedDict):
    """Authorization result, retaining separate intent and optional capture."""

    paymentIntent: PaymentIntent
    capture: NotRequired[Capture]
    ResponseMetadata: NotRequired[Dict[str, Any]]


class CapturePaymentIntentResult(TypedDict):
    """Capture result retaining both intent and capture, including pending states."""

    paymentIntent: PaymentIntent
    capture: Capture
    ResponseMetadata: NotRequired[Dict[str, Any]]
