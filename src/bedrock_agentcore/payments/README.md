# Bedrock AgentCore payments SDK

High-level Python SDK for AWS Bedrock AgentCore payments service with support for payment instrument management,
session-based payment limits, and internet native payment protocols support such as x402 and MPP for AI agent microtransactions.

## Overview

The Bedrock AgentCore Payments SDK enables AI agents to process microtransaction payments to access paid APIs,
MCP servers, and premium content. The SDK supports two payment protocols — [x402 Payment
Required](https://www.x402.org/) and [MPP (Machine Payments Protocol)](https://mpp.dev) — allowing agents to
automatically handle HTTP 402 responses and complete transactions on behalf of users. The protocol is detected
from the 402 response, so a single `generate_payment_header` call covers both
(see [Payment Header Generation](#payment-header-generation) and [MPP](#mpp-machine-payments-protocol)).

### Architecture

The payments system operates on a hierarchical structure:

```
PaymentClient (Control Plane)
  └── Payment Manager
        └── Payment Connector ──▶ Payment Credential Provider (vendor credentials)
              └── Payment Instrument (user's wallet)
                    └── Payment Session (time-bounded spending context)
```

- **Payment Credential Provider** — stores vendor credentials (e.g., Coinbase CDP API keys, Stripe Privy credentials) securely
- **Payment Manager** — top-level resource that owns connectors and orchestrates payment operations
- **Payment Connector** — links a payment manager to a credential provider for a specific payment vendor
- **Payment Instrument** — a user's registered payment method (e.g., embedded crypto wallet) created through a connector
- **Payment Session** — a time-bounded spending context with configurable limits

### Core Components

| Component | Layer | Purpose |
|-----------|-------|---------|
| `PaymentClient` | Control plane | Create and manage payment infrastructure (managers, connectors, credential providers) |
| `PaymentManager` | Data plane | Payment operations (instruments, sessions, payment processing, header generation) |
| `AgentCorePaymentsPlugin` | Framework integration | Strands Agents plugin for automatic x402 and MPP payment handling ([see Strands README](integrations/strands/README.md)) |

## Installation

```bash
pip install bedrock-agentcore
```

For Strands Agents integration:

```bash
pip install 'bedrock-agentcore[strands-agents]'
```

Or to develop locally:

```bash
git clone https://github.com/aws/bedrock-agentcore-sdk-python.git
cd bedrock-agentcore-sdk-python
uv sync
source .venv/bin/activate
```

## Prerequisites

AgentCore Payments connects to external payment providers for wallet operations. Manual connectors
require provider credentials. Coinbase CDP connectors can instead use Quick Create, where the service
provisions credentials after OAuth consent.

**Supported providers:**
- **Coinbase CDP** — API key ID, API key secret, and wallet secret
- **Stripe Privy** — App ID, app secret, and optional authorization key

## Authentication

The SDK supports two authentication modes:

### AWS IAM (Default)

Uses standard AWS credentials via any of:
- AWS CLI credentials (`aws configure`)
- Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
- IAM roles (EC2 instance roles, ECS task roles, Lambda execution roles)

### Custom JWT (Bearer Token)

For OAuth/CUSTOM_JWT authentication, provide a bearer token or token provider:

```python
from bedrock_agentcore.payments import PaymentManager

# Static bearer token (for testing)
manager = PaymentManager(
    payment_manager_arn="arn:...",
    bearer_token="your-jwt-token",
)

# Dynamic token provider (recommended for production)
manager = PaymentManager(
    payment_manager_arn="arn:...",
    token_provider=lambda: get_fresh_token(),
)
```

> **Note:** `bearer_token` and `token_provider` are mutually exclusive. When using bearer token auth,
> the service derives `userId` from the JWT `sub` claim, so `user_id` is optional on data plane calls.

### Region Resolution Order

1. `region_name` parameter passed to `PaymentManager` or `PaymentClient`
2. Region from `boto3_session` if provided
3. `AWS_REGION` environment variable
4. `boto3.Session().region_name` (checks `AWS_DEFAULT_REGION` and AWS config)
5. Default fallback: `us-west-2`

## Quick Start

```python
import os
from bedrock_agentcore.payments import PaymentManager

manager = PaymentManager(
    payment_manager_arn=os.environ["PAYMENT_MANAGER_ARN"],
    region_name="us-east-1",
)

# Create a payment instrument (embedded crypto wallet)
instrument = manager.create_payment_instrument(
    payment_connector_id=os.environ["PAYMENT_CONNECTOR_ID"],
    payment_instrument_type="EMBEDDED_CRYPTO_WALLET",
    payment_instrument_details={
        "embeddedCryptoWallet": {
            "network": "ETHEREUM",
            "linkedAccounts": [
                {"email": {"emailAddress": "user@example.com"}}
            ],
        }
    },
    user_id="user-123",
)

# Create a payment session with spending limits
session = manager.create_payment_session(
    expiry_time_in_minutes=60,
    user_id="user-123",
    limits={"maxSpendAmount": {"value": "100.00", "currency": "USD"}},
)

# Check instrument balance
balance = manager.get_payment_instrument_balance(
    payment_connector_id=os.environ["PAYMENT_CONNECTOR_ID"],
    payment_instrument_id=instrument["paymentInstrumentId"],
    chain="BASE_SEPOLIA",
    token="USDC",
    user_id="user-123",
)
print(f"Balance: {balance}")
```

## Usage

### Creating Payment Manager and Connector

> **Note:** Payment resource creation is typically done once, separately from your agent application.
> In production, create these resources through the AWS Console or a separate setup script, then use
> the `paymentManagerArn` and `paymentConnectorId` in your agent application.

```python
import os
from bedrock_agentcore.payments.client import PaymentClient

payment_client = PaymentClient(region_name="us-east-1")

response = payment_client.create_payment_manager_with_connector(
    payment_manager_name="AgentCorePaymentManager",
    payment_manager_description="Payment Manager for Agent Core",
    authorizer_type="AWS_IAM",
    role_arn="arn:aws:iam::123456789012:role/BedrockAgentCoreFullAccess",
    payment_connector_config={
        "name": "agent-core-connector",
        "description": "Payment Connector for Agent Core",
        "payment_credential_provider_config": {
            "name": "agent-core-provider",
            "credential_provider_vendor": "CoinbaseCDP",
            "credentials": {
                "api_key_id": os.environ["COINBASE_API_KEY_ID"],
                "api_key_secret": os.environ["COINBASE_API_KEY_SECRET"],
                "wallet_secret": os.environ["COINBASE_WALLET_SECRET"],
            },
        },
    },
    wait_for_ready=True,
    max_wait=300,
    poll_interval=5,
)

# Extract details from response
payment_manager_arn = response["paymentManager"]["paymentManagerArn"]
payment_connector_id = response["paymentConnector"]["paymentConnectorId"]
credential_provider_arn = response["credentialProvider"]["credentialProviderArn"]
print(f"Payment Manager ARN: {payment_manager_arn}")
print(f"Payment Connector ID: {payment_connector_id}")
print(f"Credential Provider ARN: {credential_provider_arn}")
```

The `wait_for_ready=True` parameter causes the method to poll until all resources reach READY status.
If any step fails, previously created resources are automatically rolled back.

For Stripe Privy, use `"StripePrivy"` as the `credential_provider_vendor` with the appropriate credentials:

```python
"credentials": {
    "app_id": os.environ["STRIPE_PRIVY_APP_ID"],
    "app_secret": os.environ["STRIPE_PRIVY_APP_SECRET"],
    "authorization_key": os.environ.get("STRIPE_PRIVY_AUTH_KEY", ""),  # optional
}
```

Coinbase CDP also supports Quick Create without a credential provider ARN:

```python
from bedrock_agentcore.payments import PaymentClient, PaymentConnectorProvisionMode

payment_client = PaymentClient(region_name="us-east-1")
connector = payment_client.create_payment_connector(
    payment_manager_id="payment-manager-id",
    name="coinbase-quick-create",
    connector_type="CoinbaseCDP",
    credential_provider_configurations=[],
    provision_mode=PaymentConnectorProvisionMode.QUICK_CREATE,
)

print(connector["authorizationUrl"])
```

Quick Create initially returns `PENDING_AUTHENTICATION`. Open the authorization URL, complete
consent, and then poll `get_payment_connector()` until it returns `READY`. Because consent requires
user interaction, `wait_for_ready=True` cannot be used when creating a Quick Create connector.
`get_payment_connector()` returns the live authorization URL only while authorization is pending.

---

### Rotating Connector Credentials

Quick Create connectors have service-managed credentials, so you can replace them without signing in
to the payment provider:

```python
from bedrock_agentcore.payments import CoinbaseCdpSecret, PaymentClient

payment_client = PaymentClient(region_name="us-east-1")
result = payment_client.rotate_payment_connector_credentials(
    payment_manager_id="payment-manager-id",
    payment_connector_id="payment-connector-id",
    secrets=[CoinbaseCdpSecret.API_KEY, CoinbaseCdpSecret.WALLET_SECRET],
)

print(result["status"], result["updatedAt"])
```

The rotation completes before the response returns, so there is no status to poll — on success the
connector stays `READY`, and on failure it is left unchanged and the request can be retried. Only one
rotation runs at a time per connector, so a concurrent call fails with `ConflictException`.

Rotation replaces the credentials on the connector's credential provider, so every connector sharing
that provider is affected. Replace any copy of the previous credentials that you use outside
AgentCore.

This applies only to connectors with a `provisionMode` of `QUICK_CREATE` — check
`get_payment_connector()["provisionMode"]` if you are unsure. For `MANUAL` connectors you own the
credentials: rotate them with the payment provider, then update the credential provider with the new
values.

---

### Merchant checkout: Stripe, PayPal and Amazon Pay

Merchant checkout uses payment intents on the existing `PaymentManager`. It does
not need a crypto instrument or payment session. The installed generated boto3
models and deployed service must support the target contract; SDK wrapper support
alone does not establish regional or provider availability.

Use `create_payment_manager_with_connector` with one of these credential shapes:

| Vendor | Required credential values | One secret source | Optional |
|---|---|---|---|
| `Stripe` | — | `restricted_key` or `restricted_key_config` | `publishable_key` |
| `PayPal` | `client_id`, `environment` | `client_secret` or `client_secret_config` | — |
| `AmazonPay` | `merchant_id`, `store_id`, `environment`, `amazon_pay_region` | `authorization_token` or `authorization_token_config` | — |

`environment` is `SANDBOX` or `LIVE`. Amazon Pay merchant region is `NA` or `EU`,
independent of payment currency and AWS deployment region. `JP` is not supported
for this release. A `*_config`
reference is `{"secret_id": "your-secret-id-or-arn", "json_key": "credential"}`;
both keys are required. Inline values use service-managed storage. External
references remain customer-owned; the SDK neither reads nor deletes those secrets.
For Stripe, the service enforces restricted-key validity and matching test/live
mode of the optional publishable key. No signing key or public-key ID is accepted
for Amazon Pay.

Setup creates a provider, manager and connector, then optionally waits for READY.
On failure it rolls back resources created by that invocation, including resources
whose readiness polling failed. A conflicting preexisting name fails without
updating or deleting that resource. Use the existing Identity update API explicitly
when rotating or changing an existing provider's credentials.

Create separate `PaymentManager` instances for the agent and deterministic backend,
using separate IAM roles. The agent role may Create/Get/Cancel intents and create
approval links for UI delivery. Only the backend role may Initiate/Authorize/Capture.
Never let an agent open or redeem an approval URL, and never log approval responses,
partner data, callback results or vendor secrets.

| Method | Return value |
|---|---|
| `create_payment_intent(connector_id, strategy, checkout_details, ...)` | Inner `paymentIntent` |
| `get_payment_intent(intent_id, ...)` | Inner `paymentIntent`, including captures |
| `create_buyer_approval_url(intent_id, parent_origin, ...)` | Intent ID/version, URL and expiry |
| `initiate_payment_intent(intent_id, ...)` | Partner reference and structured `partnerIntentData` |
| `authorize_payment_intent(intent_id, ...)` | `paymentIntent` and optional `capture` |
| `capture_payment_intent(intent_id, *, client_token, ...)` | `paymentIntent` and `capture` |
| `cancel_payment_intent(intent_id, ...)` | Inner `paymentIntent` |

All methods inherit the constructor's manager ARN, client configuration, agent-name
header and IAM/JWT authentication. Carry the original buyer `user_id` on every IAM
operation. JWT requests omit that field and use the JWT subject. `token_provider`
refreshes through the existing request hook, including transport retries.

Checkout money and unit prices stay decimal strings; USD and EUR, amount breakdowns,
return URLs and optional reference IDs pass unchanged to the generated client.
The service enforces arithmetic and provider-specific strategy rules. `INSTANT`
captures during authorization; `FUTURE` authorizes before later capture; Stripe
`SETUP` with `UPTO` saves a method for cumulative later charges. No application
schedule or expiry window is promised by these wrappers.

Persist a token before each logical mutation and reuse it for application retries.
Capture requires a nonempty keyword-only `client_token`: a new token requests a
new capture. All supplied tokens must also satisfy the generated model's constraints.
`CAPTURE_PENDING` is not settlement. Preserve and inspect both intent and capture
status; `PAYMENT_DECLINED` and `REAUTH_REQUIRED` remain returned states. Do not fulfill
on HTTP success alone or generate a new token to poll a pending charge.

The application functions in `examples/payments/merchant_checkout.py` show the
role split and UI handoff without choosing a browser SDK integration. See
`tests_integ/payments/README.md` for offline wire tests and sandbox acceptance gaps.
Intent `PaymentError` exceptions expose `code` and `request_id` without echoing
sensitive service/serializer details. Generic validation failures are not relabeled
as payment declines.

### Creating a Payment Instrument

Create a payment instrument for a user. Below is an example creating an Ethereum-compatible embedded crypto wallet:

```python
from bedrock_agentcore.payments import PaymentManager

manager = PaymentManager(
    payment_manager_arn=payment_manager_arn,
    region_name="us-east-1",
)

instrument = manager.create_payment_instrument(
    payment_connector_id=payment_connector_id,
    payment_instrument_type="EMBEDDED_CRYPTO_WALLET",
    payment_instrument_details={
        "embeddedCryptoWallet": {
            "network": "ETHEREUM",
            "linkedAccounts": [
                {"email": {"emailAddress": "user@example.com"}}
            ],
        }
    },
    user_id="test-user-123",
)

payment_instrument_id = instrument["paymentInstrumentId"]
```

For Solana-compatible chains, use `"SOLANA"` for the network input:

```python
instrument = manager.create_payment_instrument(
    payment_connector_id=payment_connector_id,
    payment_instrument_type="EMBEDDED_CRYPTO_WALLET",
    payment_instrument_details={
        "embeddedCryptoWallet": {
            "network": "SOLANA",
            "linkedAccounts": [
                {"email": {"emailAddress": "user@example.com"}}
            ],
        }
    },
    user_id="test-user-123",
)
```

> **Important:** Once created, the instrument must be funded and permission granted for signing
> before the agent can use it. These are end-user actions that should be completed before using
> the payment instrument in your agent.
>
> - **Coinbase**: You'll receive a `redirectUrl` in the response pointing to the Coinbase-hosted
>   WalletHub. Redirect your user there to grant signing permission and transfer funds.
> - **Stripe**: Developers use a provided URL template to host a frontend page where end users
>   can take the same actions.

---

### Querying Instrument Balance

Check the token balance for a payment instrument on a specific chain:

```python
balance = manager.get_payment_instrument_balance(
    payment_connector_id=payment_connector_id,
    payment_instrument_id=payment_instrument_id,
    chain="BASE_SEPOLIA",
    token="USDC",
    user_id="test-user-123",
)
print(f"Balance: {balance}")
```

Supported chains include `BASE_SEPOLIA`, `BASE`, `SOLANA_DEVNET`, `SOLANA_MAINNET`, etc.

---

### Creating a Payment Session

Create a payment session before processing payments:

```python
session = manager.create_payment_session(
    expiry_time_in_minutes=60,
    user_id="test-user-123",
    limits={"maxSpendAmount": {"value": "100.00", "currency": "USD"}},
)

payment_session_id = session["paymentSessionId"]
```

Check session status and remaining payment limits:

```python
session_details = manager.get_payment_session(
    payment_session_id=payment_session_id,
    user_id="test-user-123",
)
print(f"Available: {session_details.get('availableLimits', {}).get('availableSpendAmount')}")
```

List all sessions for a user:

```python
sessions = manager.list_payment_sessions(user_id="test-user-123")
```

---

### Processing Payments

Process a payment transaction directly:

```python
payment = manager.process_payment(
    payment_session_id=payment_session_id,
    payment_instrument_id=payment_instrument_id,
    payment_type="CRYPTO_X402",
    payment_input={
        "cryptoX402": {
            "version": "1",
            "payload": {
                "scheme": "exact",
                "network": "base-sepolia",
                "maxAmountRequired": "5000",
                "resource": "https://example.com/premium-api",
                "description": "Premium API access",
                "mimeType": "application/json",
                "payTo": "0x6813749E1eB9E0001A44C2684695FE8AD676cdD9",
                "asset": "0x036CbD53842c5426634e7929541eC2318f3dCF71",
            },
        }
    },
    user_id="test-user-123",
)
```

For MPP, pass `payment_type="MPP"` and forward the raw challenge header verbatim:

```python
payment = manager.process_payment(
    payment_session_id=payment_session_id,
    payment_instrument_id=payment_instrument_id,
    payment_type="MPP",
    payment_input={
        "mpp": {
            "version": "1",
            # Exactly one challenge per call, passed exactly as the server sent it.
            "wwwAuthenticateHeaders": [
                'Payment id="aB3cDeF4", realm="api.example.com", method="evm", '
                'intent="charge", request="eyJhbW91bnQ..."'
            ],
            # Optional. Authorizes charging network (gas) fees to the buyer's wallet.
            "buyerPaysGasFees": True,
        }
    },
    user_id="test-user-123",
)
# payment["paymentOutput"]["mpp"] -> {"version", "selectedPaymentId", "paymentCredential"}
```

Most callers should prefer `generate_payment_header` below, which selects the challenge and
builds the `Authorization` header for you.

---

### Payment Header Generation

Generate payment headers for HTTP 402 Payment Required responses. This is the core method
used by the Strands plugin under the hood.

Two protocols are supported and the protocol is **detected automatically** from the 402
response, so callers use the same method for both:

| 402 response contains | Protocol | Returned header |
|---|---|---|
| `WWW-Authenticate: Payment ...` | MPP | `{"Authorization": "Payment <token>"}` |
| `x402Version` + `accepts` in the body | x402 v1 | `{"X-PAYMENT": "base64..."}` |
| `Payment-Required` header | x402 v2 | `{"PAYMENT-SIGNATURE": "base64..."}` |

```python
header = manager.generate_payment_header(
    payment_instrument_id=payment_instrument_id,
    payment_session_id=payment_session_id,
    payment_required_request={
        "statusCode": 402,
        "headers": {"content-type": "application/json"},
        "body": {
            "x402Version": 1,
            "accepts": [
                {
                    "scheme": "exact",
                    "network": "base-sepolia",
                    "maxAmountRequired": "5000",
                    "resource": "https://example.com/api",
                    "payTo": "0x...",
                    "asset": "0x...",
                }
            ],
        },
    },
    user_id="test-user-123",
    network_preferences=["base-sepolia", "eip155:8453", "solana-mainnet"],
)
# Returns: {"X-PAYMENT": "base64..."} (v1) or {"PAYMENT-SIGNATURE": "base64..."} (v2)
```

**Network selection process (x402):**
1. Filter accepts to those matching the instrument's blockchain type (Ethereum or Solana)
2. Use provided `network_preferences` or fall back to the default `NETWORK_PREFERENCES`
3. Pick the first network from preferences that matches a filtered accept
4. If no match found, return the first filtered accept

For x402 `upto` requirements, `permit2_allowance_limit` can opt into the required Permit2
allowance transaction:

```python
header = manager.generate_payment_header(
    payment_instrument_id=payment_instrument_id,
    payment_session_id=payment_session_id,
    payment_required_request=payment_required_request,
    user_id="user-123",
    permit2_allowance_limit="1000000",
)
```

The value is a positive ASCII integer of 1–78 digits in the asset's smallest denomination.
It is sent only when the selected x402 requirement uses `scheme="upto"` and is omitted for
`exact` or scheme-less requirements.

---

### MPP (Machine Payments Protocol)

[MPP](https://mpp.dev) servers answer with `402 Payment Required` and advertise their payment
options as `WWW-Authenticate: Payment` challenges. The same `generate_payment_header` call
handles them — pass the 402 response through and attach the returned header on retry:

```python
header = manager.generate_payment_header(
    payment_instrument_id=payment_instrument_id,
    payment_session_id=payment_session_id,
    payment_required_request={
        "statusCode": 402,
        "headers": {
            # One challenge per payment option. Repeated headers may also be
            # passed as a list of strings.
            "WWW-Authenticate": (
                'Payment id="aB3cDeF4", realm="api.example.com", method="evm", '
                'intent="charge", request="eyJhbW91bnQ...", expires="2026-04-01T12:05:00Z", '
                'Payment id="sol-1", realm="api.example.com", method="solana", '
                'intent="charge", request="eyJhbW91bnQ..."'
            ),
        },
        "body": {},
    },
    user_id="test-user-123",
)
# Returns: {"Authorization": "Payment <base64url-token>"}

# Retry the original request with the header attached.
response = httpx.get("https://api.example.com/resource", headers=header)
```

**Supported methods and intents**

| Payment method | Satisfied by instrument network |
|---|---|
| `evm` | `ETHEREUM` |
| `tempo` | `ETHEREUM` (Tempo is an EVM chain) |
| `solana` | `SOLANA` |

Only the `charge` intent is implemented. Challenges advertising `session` or `subscription`
are filtered out. A challenge with no `intent` param is treated as `charge`.

**Challenge selection process**

`ProcessPayment` fulfills exactly one challenge per call, so the SDK reduces the advertised
options to the single one your instrument can pay:

1. Drop challenges whose `intent` is not `charge`
2. Drop challenges whose `expires` is in the past
3. Keep only challenges whose `method` the instrument's blockchain can satisfy
4. Order the survivors by `network_preferences` (default `NETWORK_PREFERENCES`), deriving each
   challenge's network from its decoded `request` — `methodDetails.chainId` becomes
   `eip155:<chainId>`, and Solana's `methodDetails.network` becomes `solana-mainnet` /
   `solana-devnet` / `solana-testnet` (defaults to mainnet when absent)
5. Break ties on the soonest expiry, then on the order the server advertised them

Selection failures raise `PaymentError` **before** any service call, so an unsatisfiable 402
never consumes session budget.

The selected challenge's raw header value is forwarded to the service **verbatim**. This is
deliberate: the challenge HMAC binds to the exact base64url `request`/`opaque` bytes, so the
SDK never re-encodes them. Unknown auth-params are preserved rather than rejected, per the
specification's "unknown parameters must be ignored by clients" rule.

**Network (gas) fees**

An MPP challenge advertises who sponsors blockchain network fees via its
`methodDetails.feePayer` flag: `true` means the seller sponsors them, `false` or absent (the
protocol default) means the buyer pays them from the paying wallet, on top of the challenge
`amount`.

Because that extra cost is **not visible in the challenge `amount`**, the service does not
assume the buyer accepts it. When a challenge does not offer seller-sponsored fees, the payment
is signed only if you pass `buyer_pays_gas_fees=True`; otherwise it fails with a validation
error so you can decide — or obtain a challenge whose seller sponsors fees.

```python
header = manager.generate_payment_header(
    payment_instrument_id=payment_instrument_id,
    payment_session_id=payment_session_id,
    payment_required_request=payment_required_request,
    user_id="test-user-123",
    # Explicitly accept paying network fees from the buyer's wallet.
    buyer_pays_gas_fees=True,
)
```

The parameter is optional and tri-state:

| Value | Meaning |
|---|---|
| omitted / `None` | Field is not sent; the protocol default applies (buyer declines) |
| `False` | Buyer explicitly declines to pay network fees |
| `True` | Buyer authorizes network fees charged to their own wallet |

Only `True`, `False`, or `None` are accepted — other values raise `PaymentError` rather than
being coerced. This is deliberate: `bool("false")` is `True` in Python, so coercion would let the
string `"false"` authorize wallet charges. Authorizing network fees must be unambiguous.

It has no effect on challenges where the seller already sponsors fees
(`methodDetails.feePayer=true`), and is ignored on the x402 path. Both framework integrations
expose it as `buyer_pays_gas_fees` on their config.

**Responses advertising both MPP and x402**

Some endpoints advertise both protocols in the same 402. MPP is preferred, but if no advertised
MPP challenge is satisfiable by the payment instrument and the response also carries a usable
x402 requirement, the SDK falls back to x402 rather than failing the payment:

| 402 contents | Outcome |
|---|---|
| Satisfiable MPP challenge (± x402) | Paid via MPP → `Authorization` |
| MPP challenge the instrument cannot satisfy **+** usable x402 `accepts` | Falls back to x402 → `X-PAYMENT` |
| MPP challenge the instrument cannot satisfy, no usable x402 | `PaymentError` |

The fallback applies **only** to challenge-selection failures, which happen before anything is
submitted. A failure after the payment has been sent to the service always propagates — retrying
under x402 at that point could charge the buyer twice.

**Working with challenges directly**

The parsing and selection helpers are exported for callers who need them:

```python
from bedrock_agentcore.payments import (
    extract_challenges,
    is_mpp_payment_required,
    select_challenge,
)

if is_mpp_payment_required(payment_required_request):
    challenges = extract_challenges(payment_required_request)
    selected = select_challenge(challenges, instrument_network="ETHEREUM")
    print(selected["id"], selected["method"], selected["raw"])
```
---

### Deleting Resources

#### Data Plane (PaymentManager)

Delete a payment session (hard delete — permanently removes the record):

```python
result = manager.delete_payment_session(
    payment_session_id="payment-session-abc123",
    user_id="user-123",
)
# result: {"status": "DELETED"}
```

Delete a payment instrument (soft delete — marks as DELETED, preserved for audit):

```python
result = manager.delete_payment_instrument(
    payment_instrument_id="payment-instrument-xyz789",
    payment_connector_id="connector-456",
    user_id="user-123",
)
# result: {"status": "DELETED"}
```

> **Note:** Deleting a non-existent or already-deleted resource raises `PaymentSessionNotFound`
> or `PaymentInstrumentNotFound`.

#### Control Plane (PaymentClient)

```python
from bedrock_agentcore.payments.client import PaymentClient

client = PaymentClient(region_name="us-east-1")

# Delete connector first, then manager
client.delete_payment_connector(
    payment_manager_id="pm-123",
    payment_connector_id="connector-456",
)

client.delete_payment_manager(payment_manager_id="pm-123")
```

> **Important:** Delete resources in the correct order to avoid dependency errors:
> 1. Delete payment instruments first
> 2. Delete payment sessions
> 3. Delete payment connectors
> 4. Delete the payment manager last

---

### Using CUSTOM_JWT (Bearer Token) Authentication

When your payment manager uses `CUSTOM_JWT` authorizer type, configure the `PaymentManager` with a
bearer token or token provider. The service derives `userId` from the JWT `sub` claim, so `user_id`
is optional on all data plane calls.

#### Setting Up a CUSTOM_JWT Payment Manager

```python
from bedrock_agentcore.payments.client import PaymentClient

client = PaymentClient(region_name="us-east-1")

manager_response = client.create_payment_manager(
    name="JWTPaymentManager",
    role_arn="arn:aws:iam::123456789012:role/BedrockAgentCoreFullAccess",
    authorizer_type="CUSTOM_JWT",
    authorizer_configuration={
        "customJWTConfiguration": {
            "issuer": "https://cognito-idp.us-east-1.amazonaws.com/us-east-1_EXAMPLE",
            "audiences": ["your-client-id"],
        }
    },
    wait_for_ready=True,
)
```

#### Using PaymentManager with a Token Provider

```python
import requests
from bedrock_agentcore.payments import PaymentManager

def get_fresh_token() -> str:
    """Fetch a fresh JWT from your identity provider."""
    resp = requests.post(
        "https://your-domain.auth.us-east-1.amazoncognito.com/oauth2/token",
        data={
            "grant_type": "client_credentials",
            "client_id": "your-client-id",
            "client_secret": "your-client-secret",
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    resp.raise_for_status()
    return resp.json()["access_token"]

manager = PaymentManager(
    payment_manager_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:payment-manager/pm-jwt",
    region_name="us-east-1",
    token_provider=get_fresh_token,  # Called before each request
)

# user_id is not required — the service extracts it from the JWT 'sub' claim
instrument = manager.create_payment_instrument(
    payment_connector_id="connector-456",
    payment_instrument_type="EMBEDDED_CRYPTO_WALLET",
    payment_instrument_details={
        "embeddedCryptoWallet": {
            "network": "ETHEREUM",
            "linkedAccounts": [
                {"email": {"emailAddress": "user@example.com"}}
            ],
        }
    },
)
```

> **Note:** `bearer_token` and `token_provider` are mutually exclusive. Use `token_provider` in
> production for automatic token refresh. Use `bearer_token` for quick testing with a known token.

---

### Control Plane Operations

For individual resource management (alternative to `create_payment_manager_with_connector`):

```python
from bedrock_agentcore.payments.client import PaymentClient

client = PaymentClient(region_name="us-east-1")

# Create a payment manager
manager_response = client.create_payment_manager(
    name="MyPaymentManager",
    role_arn="arn:aws:iam::123456789012:role/PaymentRole",
    authorizer_type="AWS_IAM",
    wait_for_ready=True,
)

# Create a payment connector
connector_response = client.create_payment_connector(
    payment_manager_id=manager_response["paymentManagerId"],
    name="MyCoinbaseConnector",
    connector_type="CoinbaseCDP",
    credential_provider_configurations=[
        {"coinbaseCDP": {"credentialProviderArn": "arn:..."}}
    ],
    wait_for_ready=True,
)

# List payment managers
managers = client.list_payment_managers(max_results=10)

# List connectors for a manager
connectors = client.list_payment_connectors(
    payment_manager_id=manager_response["paymentManagerId"],
)

# Update a payment manager
client.update_payment_manager(
    payment_manager_id=manager_response["paymentManagerId"],
    description="Updated description",
)
```

---

## Error Handling

### Common Exceptions

```python
from bedrock_agentcore.payments import (
    PaymentError,
    PaymentInstrumentNotFound,
    PaymentSessionNotFound,
    InvalidPaymentInstrument,
    InsufficientBudget,
    PaymentSessionExpired,
    PaymentInstrumentConfigurationRequired,
    PaymentSessionConfigurationRequired,
)

try:
    payment = manager.process_payment(
        payment_session_id="session-456",
        payment_instrument_id="instrument-789",
        payment_type="CRYPTO_X402",
        payment_input={...},
        user_id="user-123",
    )
except PaymentInstrumentNotFound:
    print("Payment instrument not found. Create one first.")
except PaymentSessionNotFound:
    print("Payment session not found or expired.")
except PaymentSessionExpired:
    print("Payment session has expired. Create a new session.")
except InsufficientBudget:
    print("Payment amount exceeds remaining session budget.")
except InvalidPaymentInstrument:
    print("Payment instrument is invalid or inactive.")
except PaymentError as e:
    print(f"Payment operation failed: {e}")
```

### Best Practices for Error Handling

1. **Handle specific exceptions first** — catch `PaymentInstrumentNotFound`, `InsufficientBudget`, etc. before the generic `PaymentError`
2. **Handle rate limiting gracefully** — catch `ClientError` with `ThrottlingException` code and retry with backoff
3. **Log errors for debugging** — use structured logging with `exc_info=True` for full tracebacks

---

## Best Practices

### Infrastructure Setup

- Use `create_payment_manager_with_connector()` for one-step setup with automatic rollback
- Use `PaymentClient` only for control plane operations (creating/managing managers and connectors)
- Use `PaymentManager` for all data plane operations (instruments, sessions, payments)

### Instrument Management

- Use `EMBEDDED_CRYPTO_WALLET` as the instrument type
- Ensure instruments are funded and signing permissions are granted before use
- Use `"ETHEREUM"` or `"SOLANA"` for the network field

### Session Management

- Set appropriate `expiry_time_in_minutes` values (15–480 minutes)
- Configure spending limits to control maximum transaction amounts
- Monitor remaining payment limits via `get_payment_session` before processing payments

### Network Preferences

- Provide `network_preferences` to control blockchain network selection order
- Default preferences prioritize Solana (fast, low cost) then Ethereum networks
- Ensure your payment instrument's network matches at least one accept in the x402 payload

### Security

- Use IAM roles instead of hardcoded credentials in production
- Use `token_provider` (callable) over static `bearer_token` for automatic token refresh
- Never log or expose bearer tokens or API key secrets
- Use `client_token` for idempotent payment operations

### Thread Safety

- `PaymentManager` is **not** thread-safe — create separate instances for concurrent operations
- Reuse instances within a single thread for connection pooling benefits

---

## API Reference

### PaymentManager Methods

| Method | Description |
|--------|-------------|
| `create_payment_instrument()` | Create a payment instrument (embedded crypto wallet) |
| `get_payment_instrument()` | Retrieve payment instrument details |
| `get_payment_instrument_balance()` | Query token balance for an instrument on a specific chain |
| `list_payment_instruments()` | List payment instruments for a user |
| `delete_payment_instrument()` | Delete a payment instrument (soft delete) |
| `create_payment_session()` | Create a time-bounded payment session with spending limits |
| `get_payment_session()` | Retrieve payment session details |
| `list_payment_sessions()` | List payment sessions for a user |
| `delete_payment_session()` | Delete a payment session (hard delete) |
| `process_payment()` | Process a payment transaction |
| `generate_payment_header()` | Generate payment headers for 402 responses (x402 or MPP, auto-detected) |

### PaymentManager Constructor Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `payment_manager_arn` | `str` | Yes | ARN of the payment manager instance |
| `region_name` | `Optional[str]` | No | AWS region for the client |
| `boto3_session` | `Optional[boto3.Session]` | No | Custom boto3 session |
| `boto_client_config` | `Optional[BotocoreConfig]` | No | Custom botocore client config |
| `agent_name` | `Optional[str]` | No | Agent name propagated via HTTP header |
| `bearer_token` | `Optional[str]` | No | Static JWT for CUSTOM_JWT auth |
| `token_provider` | `Optional[Callable[[], str]]` | No | Callable returning fresh JWT |

### PaymentClient Methods

| Method | Description |
|--------|-------------|
| `create_payment_manager()` | Create a payment manager resource |
| `get_payment_manager()` | Retrieve payment manager details |
| `list_payment_managers()` | List payment managers |
| `update_payment_manager()` | Update a payment manager |
| `delete_payment_manager()` | Delete a payment manager |
| `create_payment_connector()` | Create a payment connector |
| `get_payment_connector()` | Retrieve payment connector details |
| `list_payment_connectors()` | List payment connectors for a manager |
| `update_payment_connector()` | Update a payment connector |
| `rotate_payment_connector_credentials()` | Rotate a connector's service-managed credentials |
| `delete_payment_connector()` | Delete a payment connector |
| `create_payment_manager_with_connector()` | One-step setup with automatic rollback |

### Exception Classes

| Exception | Description |
|-----------|-------------|
| `PaymentError` | Base exception for all payment operations |
| `PaymentInstrumentNotFound` | Payment instrument does not exist |
| `PaymentSessionNotFound` | Payment session does not exist |
| `InvalidPaymentInstrument` | Payment instrument is invalid or inactive |
| `InsufficientBudget` | Payment amount exceeds remaining payment limits |
| `PaymentSessionExpired` | Payment session has expired |
| `PaymentInstrumentConfigurationRequired` | Payment instrument ID not configured |
| `PaymentSessionConfigurationRequired` | Payment session ID not configured |

### Constants

| Constant | Description |
|----------|-------------|
| `PaymentManagerStatus` | Payment manager resource statuses (CREATING, READY, etc.) |
| `PaymentConnectorStatus` | Payment connector statuses |
| `PaymentConnectorType` | Supported connector types (CoinbaseCDP, StripePrivy) |
| `PaymentConnectorProvisionMode` | Connector provisioning modes (MANUAL, QUICK_CREATE) |
| `CoinbaseCdpSecret` | Rotatable Coinbase CDP secrets (API_KEY, WALLET_SECRET) |
| `PaymentsAuthorizerType` | Authorizer types (AWS_IAM, CUSTOM_JWT) |
| `NETWORK_PREFERENCES` | Default blockchain network preference order |
| `DEFAULT_MAX_RESULTS` | Default pagination limit (100) |

---

## Strands Agents Integration

For automatic x402 payment handling in Strands Agents, see the dedicated
[Strands AgentCore Payments Plugin README](integrations/strands/README.md).

The plugin provides:
- Automatic interception and processing of HTTP 402 responses
- Built-in payment query tools for agents
- Interrupt-based error handling for payment failures
- Configurable auto-payment and tool allowlists

## AWS Billing connector setup

AWS Billing control-plane setup uses `PaymentConnectorType.AWS_BILLING` (`AwsBilling`).
It needs no payment credential provider, OAuth consent, or Quick Create flow. The service
uses its separately provisioned service-linked role; neither setup method creates that
role or accepts a caller-selected billing role ARN. The payment manager still needs its
existing execution role and authorizer configuration.

```python
from bedrock_agentcore.payments import PaymentClient, PaymentConnectorType

client = PaymentClient(region_name="us-west-2")
connector = client.create_payment_connector(
    payment_manager_id="your-existing-payment-manager-id",
    name="billing",
    connector_type=PaymentConnectorType.AWS_BILLING.value,
    client_token="persist-this-token-for-this-create-operation",
)

# Alternatively, create both resources with rollback on setup or readiness failure.
resources = client.create_payment_manager_with_connector(
    payment_manager_name="billing-manager",
    payment_manager_description="AWS Billing payments",
    authorizer_type="AWS_IAM",
    role_arn="arn:aws:iam::123456789012:role/PaymentManagerExecutionRole",
    payment_connector_config={"name": "billing", "aws_billing": True},
    wait_for_ready=True,
)
```

The one-step result contains `paymentManager` and `paymentConnector`, with no
`credentialProvider`. Billing configuration rejects credential-provider, Quick Create,
and billing-role fields before creating any resource. If setup fails, rollback attempts
to delete only resources created by this invocation. The low-level method sends an
explicit empty `credentialProviderConfigurations` list for generated-client compatibility.

This is a control-plane addition only. AWS Billing `ProcessPayment`, seller headers,
offer selection, payment instruments/sessions, and automatic framework handling are
not implemented by this setup path; existing x402/MPP integrations are unchanged.
The connector response model does not expose the billing role, so the SDK does not
promise that role in returned connector details. Requires `boto3`/`botocore` 1.44.15 or
later.

## Invocation-bound payment intent tools

`PaymentInvocationContext`, `PaymentIntentTools`, and `PaymentIntentTokens` are
optional application adapters. Applications can bind payment intent actions to
their authorized users while keeping workflow logic in the application. This helper
wraps the existing payment intent operations, with the same provider, currency and
approval constraints. The context parser accepts the CLI's top-level JSON keys; it does not authenticate the caller:

| CLI flag | JSON key |
|---|---|
| `--payment-user-id` | `user_id` |
| `--payment-intent-id` | `payment_intent_id` |
| `--payment-instrument-id` | `payment_instrument_id` |
| `--payment-session-id` | `payment_session_id` |

```python
from bedrock_agentcore.payments import PaymentInvocationContext

# authenticated_user comes from verified application authentication/authorization,
# independently of payload and any caller-controlled Runtime user header.
context = PaymentInvocationContext.from_payload(
    payload, authenticated_user_id=authenticated_user
)
```

An omitted body `user_id` uses the application's independently authenticated user.
If present, `user_id` must be nonblank and exactly match that authorized user.
Intent IDs are not proof of ownership, approval, or settlement. Intent context
cannot contain instrument/session IDs. Unrelated payload fields are ignored and the
input is not mutated. Runtime identity/session headers are separate from payment
user/session context.

Create a fresh `PaymentIntentTools` and fresh framework tools for every invocation.
Bind an authorized `PaymentManager`, context, connector, capture strategy, trusted
`checkout_details`, parent origin, and application-persisted
`PaymentIntentTokens(create=..., approval=..., cancel=...)`. None of these are
model tool parameters. `checkout_details`, `merchant`, buyer approval fields and
operation names remain the service contract; the helper does not rename them.
Payment details are deep-copied at construction and before calls.
Use a new helper and token set for a new logical payment. Repeated Create calls,
including an invocation resuming an intent ID, inspect the same intent. A failed
Create retries with the same token. The application must reload the same durable
tokens and trusted payment details across invocation retries.

The Strands tool factory returns only Create/Get/Cancel/approval-delivery tools:

```python
# Install bedrock-agentcore[strands-agents] for Strands.
from bedrock_agentcore.payments.integrations.strands import create_payment_intent_tools
tools = create_payment_intent_tools(intent_tools)
# Pass tools to strands.Agent(model=application_model, tools=tools).
```

Agent-visible results allow only intent ID, intent/approval status, capture strategy,
and individual capture IDs/statuses. Nested checkout details, partner data, URLs and
callback values are excluded. A pending capture stays `CAPTURE_PENDING` independently
of the intent's status; these summaries do not authorize fulfillment.

Approval delivery requires an explicit synchronous `deliver_approval` application
callback. It receives the full sensitive approval response and must route it only to
that authenticated user's UI. The tool returns an ID and delivery acknowledgment,
never the URL. No callback means no approval API call. Callback errors are redacted;
retry delivery with the same persisted approval token. Async callbacks, including a
sync callback returning an awaitable, fail closed. Do not send callback data through
logs, model messages, or generic tool-response rendering.

The tools cannot Initiate/Authorize/Capture, select another user/intent, override
prices, or open approval URLs. They do not add or enforce IAM policies themselves:
choose application roles permitting the intended operations, and invoke
Initiate/Authorize/Capture directly through an appropriately authorized
`PaymentManager`. Bearer credentials must represent the same application-authorized user. Actual backend/service permissions remain the
authorization boundary.

`examples/payments/payment_intent_invocation.py` is a runnable local wiring example with
actual framework tools and an in-memory service double:

```bash
python examples/payments/payment_intent_invocation.py --framework strands
```

It demonstrates identity validation before client creation, payment-data loading
or UI access, trusted payment/token loading, and a separate UI channel. It makes no AWS, model, or browser calls.
`examples/payments/merchant_checkout.py` retains the separate backend lifecycle.
Neither example replaces application authentication or constitutes deployed checkout
acceptance.

For legacy 402 invocation, call `context.legacy_config(template)` and construct a
fresh existing Strands plugin or LangGraph middleware from the returned config.
The template's user must be unset (JWT configuration) or match the authorized user.
The copy preserves existing auth/policy/402 options, copies mutable collections,
and replaces instrument/session IDs, clearing omitted IDs so a prior session cannot
leak into a new request. Each framework can then mutate its own auto-session state.
No legacy payment processing behavior changes.

For v0 CLI migration, pass `--payment-user-id` explicitly and use a headless JSON
payload. Replace the old CLI `--auto-session` convenience by explicitly calling the
existing SDK `PaymentManager.create_payment_session`, then pass the returned ID with
`--payment-session-id`. Current v1 CLI does not have a payment session create command.
Existing SDK lazy-session behavior remains available but is not silently substituted
for the old CLI convenience.


### Application diagnostics and safe logging

Control-plane setup errors retain the original exception in `__cause__`, including
service validation details such as an invalid role ARN. JWT token-provider failures
also retain their original cause so application code can diagnose refresh failures.
These causes can contain sensitive service or callback data: do not forward their
tracebacks to model tools or log them without application redaction. PaymentClient's
own error logs include only safe error codes, request IDs and locally validated field
names. Payment intent tool errors keep generic messages while preserving a
`PaymentError`'s `code` and `request_id` for application handling.

`legacy_config` copies configuration collection containers but preserves the
application's handler and callback instances, including their state and locks.
Applications remain responsible for making shared handlers safe for concurrent use.
