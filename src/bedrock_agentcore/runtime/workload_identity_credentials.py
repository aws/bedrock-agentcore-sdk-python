"""Workload identity credentials for agents on AgentCore Runtime.

On AgentCore Runtime, every request to the agent carries an encrypted workload
identity context in the ``X-Amzn-Bedrock-AgentCore-Runtime-Encrypted-Workload-Identity-Context``
header. The agent exchanges it, signing with its execution role credentials, for
execution role credentials decorated with the agent's workload identity
(``GetIAMWorkloadIdentityCredentials``).

This module makes the AWS SDK calls an agent makes use those credentials without
code changes:

* In process, a botocore credential provider is placed just ahead of the instance
  metadata provider (``iam-role``) in every credential chain botocore builds. It
  returns one process-wide refreshable credentials object, so clients and sessions
  created at any time share the same credentials. Credentials that the application
  configures itself (keys passed to a client, environment variables, profiles,
  container credentials) keep taking precedence.
* For other processes, a loopback credentials endpoint serves the same credentials
  in the container credentials format. See ``credentials_endpoint``.

Nothing changes until a request carries the header. Until then the provider serves
the execution role credentials, as the instance metadata provider would. Execution
role credentials are read from the instance metadata service again for each new
session, and the first request of each new session switches the shared credentials
to that session's credentials. The app stores the header in
``BedrockAgentCoreContext`` and obtains the credentials before it calls the handler,
off the event loop and only when no valid credentials are cached, so the handler's
first AWS call already uses them. If they cannot be obtained, or not within a few
seconds, the request fails and the handler does not run. Once the header has been
seen, a failure to obtain decorated credentials is raised rather
than answered with the execution role credentials.

Where the service does not support the operation, the execution role credentials
are served and the exchange is tried again after a backoff that grows up to a few
minutes.

Import ``bedrock_agentcore`` before creating boto3 clients. botocore caches the
credentials a session resolves, so clients created earlier keep the execution role
credentials; a warning lists their services when the first context arrives. If
boto3's default session already resolved the execution role credentials when the
hook is installed, it is pointed at the shared credentials, so clients created from
it afterwards use them.

Importing this module has no side effects. ``_install_workload_identity_credentials``
installs the hook; it does nothing outside AgentCore Runtime and makes no network
calls.
"""

import asyncio
import concurrent.futures
import datetime
import functools
import gc
import inspect
import json
import logging
import os
import random
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import botocore
import botocore.credentials
import botocore.session
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.client import BaseClient
from botocore.credentials import CredentialProvider, Credentials, ReadOnlyCredentials, RefreshableCredentials
from botocore.exceptions import BotoCoreError, CredentialRetrievalError
from botocore.httpsession import URLLib3Session
from botocore.utils import get_environ_proxies, parse_timestamp

from .._utils.endpoints import get_data_plane_endpoint, validate_region
from .._utils.user_agent import build_user_agent_suffix
from .credentials_endpoint import CredentialsEndpoint
from .models import AGENTCORE_RUNTIME_EXECUTION_ENV, WORKLOAD_IDENTITY_CONTEXT_HEADER

logger = logging.getLogger(__name__)

PROVIDER_METHOD = "agentcore-workload-identity"
PROVIDER_CANONICAL_NAME = "AgentCoreWorkloadIdentity"
_INSTANCE_METADATA_METHOD = "iam-role"
_CONTAINER_METHOD = "container-role"

_SIGNING_NAME = "bedrock-agentcore"
_OPERATION_PATH = "/identities/GetIAMWorkloadIdentityCredentials"
_UNKNOWN_OPERATION = "UnknownOperationException"

# botocore versions this integration has been tested with: [minimum, maximum).
_MIN_BOTOCORE_VERSION = (1, 33, 2)
_MAX_BOTOCORE_VERSION = (2, 0, 0)

# Refresh windows of the shared credentials. A refresh is attempted when fewer than
# ADVISORY seconds remain; callers wait for one when fewer than MANDATORY remain.
ADVISORY_REFRESH_SECONDS = 15 * 60
MANDATORY_REFRESH_SECONDS = 10 * 60
# Execution role credentials served before any request carried a workload identity
# context are reported with this lifetime, so they are re-read regularly.
BASE_REPORTED_LIFETIME_SECONDS = ADVISORY_REFRESH_SECONDS + 5 * 60
# A refresh token this close to its expiry is not used; a new issue is requested instead.
_REFRESH_TOKEN_EXPIRY_MARGIN_SECONDS = 60
# Added to the clock of the shared credentials while a new session waits for its
# credentials, so their next use refreshes them.
_SWITCH_CLOCK_OFFSET = datetime.timedelta(days=365)
# When the service does not support the operation, the execution role credentials are
# served and the exchange is tried again after this backoff, doubled up to the cap.
_UNAVAILABLE_INITIAL_BACKOFF_SECONDS = 30
_UNAVAILABLE_MAX_BACKOFF_SECONDS = 5 * 60
# How many times a fetch is repeated when a newer session arrives while it is in flight.
_MAX_SESSION_CATCH_UP = 3

# Retries for throttling, server errors and connection errors.
_MAX_ATTEMPTS = 4
_BASE_RETRY_DELAY_SECONDS = 0.2
_MAX_RETRY_DELAY_SECONDS = 2.0
_CONNECT_TIMEOUT_SECONDS = 2.0
_READ_TIMEOUT_SECONDS = 5.0
# How long a request waits for credentials before its handler runs. Past it, the
# request fails and the handler does not run.
_PREPARE_BUDGET_SECONDS = 5.0


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _is_agentcore_runtime() -> bool:
    return os.environ.get("AWS_EXECUTION_ENV") == AGENTCORE_RUNTIME_EXECUTION_ENV


def _region() -> Optional[str]:
    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")


# ---------------------------------------------------------------------------
# Data plane client
# ---------------------------------------------------------------------------


class WorkloadIdentityCredentialsError(Exception):
    """A ``GetIAMWorkloadIdentityCredentials`` call failed.

    The message carries the HTTP status and error code only, never request or
    response content.
    """

    def __init__(self, message: str, status: Optional[int] = None, code: Optional[str] = None) -> None:
        """Initialize the error."""
        super().__init__(message)
        self.status = status
        self.code = code


class _InvalidRequestError(WorkloadIdentityCredentialsError):
    """HTTP 400: the encrypted context or refresh token is invalid or expired."""


class _AccessDeniedError(WorkloadIdentityCredentialsError):
    """HTTP 403."""


class _UnknownOperationError(WorkloadIdentityCredentialsError):
    """The service does not support the operation."""


class _RetryableError(WorkloadIdentityCredentialsError):
    """Throttling, a server error or a connection error."""


@dataclass(frozen=True)
class _IssuedCredentials:
    access_key: str
    secret_key: str
    token: str
    expiration: datetime.datetime
    assumed_role_arn: Optional[str]
    refresh_token: Optional[str]
    refresh_token_expiration: Optional[datetime.datetime]

    def __repr__(self) -> str:
        return f"_IssuedCredentials(expiration={self.expiration.isoformat()})"


def _verify_value(verify: Optional[Union[bool, str]]) -> Union[bool, str]:
    """Resolve certificate verification as botocore does for its clients."""
    if verify is None:
        verify = os.environ.get("REQUESTS_CA_BUNDLE", True)
    if isinstance(verify, str) and not verify.strip():
        # An empty bundle path would turn verification off.
        raise WorkloadIdentityCredentialsError("The configured CA bundle is empty")
    return verify


def _parse_time(value: Any) -> datetime.datetime:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.datetime.fromtimestamp(value, datetime.timezone.utc)
    if isinstance(value, str):
        parsed: datetime.datetime = parse_timestamp(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=datetime.timezone.utc)
    raise ValueError("unsupported timestamp")


def _account_id_from_arn(arn: Optional[str]) -> Optional[str]:
    parts = arn.split(":") if arn else []
    return parts[4] if len(parts) > 5 and parts[4] else None


def _error_code(headers: Mapping[str, str], data: Any) -> Optional[str]:
    code = headers.get("x-amzn-ErrorType") or headers.get("X-Amzn-ErrorType")
    if not code and isinstance(data, dict):
        code = data.get("__type") or data.get("code") or data.get("Code")
    if not code or not isinstance(code, str):
        return None
    return code.split(":", 1)[0].rsplit("#", 1)[-1]


class _WorkloadIdentityCredentialsClient:
    """Calls ``GetIAMWorkloadIdentityCredentials`` on the AgentCore data plane.

    Requests are signed with SigV4 using credentials from ``base_credentials`` and
    sent with botocore's HTTP session, so they go through the proxy that
    ``HTTPS_PROXY``/``HTTP_PROXY`` and ``NO_PROXY`` select and are verified against
    the same CA bundle as AWS SDK clients. botocore's own retries and redirects are
    off; this client retries itself.

    Args:
        region: Region of the data plane endpoint.
        base_credentials: Returns the credentials to sign with.
        endpoint_url: Data plane endpoint. Defaults to the Region's endpoint, which
            ``BEDROCK_AGENTCORE_DP_ENDPOINT`` overrides.
        verify: Certificate verification, as for an AWS SDK client: a CA bundle path,
            or False to turn verification off. Defaults to ``REQUESTS_CA_BUNDLE``,
            else the default trust store. ``_default_client`` passes the configured
            ``ca_bundle`` (``AWS_CA_BUNDLE``).
        http_session: botocore HTTP session to send requests with.
        sleep: Called with the delay between retries.
    """

    def __init__(
        self,
        region: str,
        base_credentials: Callable[[], ReadOnlyCredentials],
        endpoint_url: Optional[str] = None,
        verify: Optional[Union[bool, str]] = None,
        http_session: Optional[Any] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the client."""
        self._region = validate_region(region)
        self._base_credentials = base_credentials
        self._url = (endpoint_url or get_data_plane_endpoint(self._region)).rstrip("/") + _OPERATION_PATH
        self._http = http_session or URLLib3Session(
            verify=_verify_value(verify),
            proxies=get_environ_proxies(self._url),
            timeout=(_CONNECT_TIMEOUT_SECONDS, _READ_TIMEOUT_SECONDS),
        )
        self._sleep = sleep
        self._user_agent = build_user_agent_suffix(feature="workload-identity-credentials")

    def issue(self, encrypted_context: str) -> _IssuedCredentials:
        """Exchange an encrypted workload identity context for credentials."""
        return self._call({"mode": {"issue": {"encryptedContext": encrypted_context}}})

    def refresh(self, refresh_token: str) -> _IssuedCredentials:
        """Exchange a refresh token for new credentials."""
        return self._call({"mode": {"refresh": {"refreshToken": refresh_token}}})

    def _call(self, body: Dict[str, Any]) -> _IssuedCredentials:
        payload = json.dumps(body).encode()
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._send(payload)
            except _RetryableError:
                if attempt >= _MAX_ATTEMPTS:
                    raise
                delay = min(_MAX_RETRY_DELAY_SECONDS, _BASE_RETRY_DELAY_SECONDS * (2 ** (attempt - 1)))
                self._sleep(delay * (0.5 + random.random() / 2))  # nosec B311 - jitter, not security

    def _send(self, payload: bytes) -> _IssuedCredentials:
        request = AWSRequest(
            method="POST",
            url=self._url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": self._user_agent},
        )
        SigV4Auth(self._base_credentials(), _SIGNING_NAME, self._region).add_auth(request)
        try:
            response = self._http.send(request.prepare())
        except BotoCoreError as e:
            raise _RetryableError(f"GetIAMWorkloadIdentityCredentials request failed: {type(e).__name__}") from None

        try:
            data = json.loads(response.content) if response.content else {}
        except ValueError:
            data = None
        status = response.status_code
        if 200 <= status < 300 and isinstance(data, dict):
            return self._parse(data)

        code = _error_code(response.headers, data)
        message = f"GetIAMWorkloadIdentityCredentials failed: HTTP {status}" + (f" ({code})" if code else "")
        if code == _UNKNOWN_OPERATION:
            raise _UnknownOperationError(message, status, code)
        if status == 400:
            raise _InvalidRequestError(message, status, code)
        if status == 403:
            raise _AccessDeniedError(message, status, code)
        if status == 429 or status >= 500:
            raise _RetryableError(message, status, code)
        raise WorkloadIdentityCredentialsError(message, status, code)

    @staticmethod
    def _parse(data: Dict[str, Any]) -> _IssuedCredentials:
        try:
            credentials = data["credentials"]
            refresh_token_expiration = data.get("refreshTokenExpiration")
            return _IssuedCredentials(
                access_key=credentials["accessKeyId"],
                secret_key=credentials["secretAccessKey"],
                token=credentials["sessionToken"],
                expiration=_parse_time(credentials["expiration"]),
                assumed_role_arn=data.get("assumedRoleArn"),
                refresh_token=data.get("refreshToken"),
                refresh_token_expiration=(
                    _parse_time(refresh_token_expiration) if refresh_token_expiration is not None else None
                ),
            )
        except (KeyError, TypeError, ValueError):
            raise WorkloadIdentityCredentialsError(
                "GetIAMWorkloadIdentityCredentials returned an unexpected response"
            ) from None


# ---------------------------------------------------------------------------
# Shared credentials
# ---------------------------------------------------------------------------


def _original_credential_resolver_factory() -> Callable[..., Any]:
    factory = botocore.credentials.create_credential_resolver
    return getattr(factory, "__wrapped__", factory)


def _default_base_provider() -> Optional[CredentialProvider]:
    """Return botocore's instance metadata provider, configured as for a default session."""
    resolver = _original_credential_resolver_factory()(botocore.session.Session())
    provider: Optional[CredentialProvider] = resolver.get_provider(_INSTANCE_METADATA_METHOD)
    return provider


_SUPPORTS_ACCOUNT_ID = "account_id" in inspect.signature(RefreshableCredentials.__init__).parameters


class _WorkloadIdentityCredentialManager:
    """Process-wide state: the latest workload identity context and the shared credentials.

    Args:
        client_factory: Builds the data plane client from a base credentials callable.
        base_provider_factory: Returns the provider of the execution role credentials.
        clock: Returns the current time.
    """

    def __init__(
        self,
        client_factory: Optional[Callable[[Callable[[], ReadOnlyCredentials]], Any]] = None,
        base_provider_factory: Callable[[], Optional[CredentialProvider]] = _default_base_provider,
        clock: Callable[[], datetime.datetime] = _utc_now,
    ) -> None:
        """Initialize the manager."""
        self._client_factory = client_factory or self._default_client
        self._base_provider_factory = base_provider_factory
        self._clock = clock

        # Guards the context fields below. Never held during I/O.
        self._state_lock = threading.Lock()
        self._session_id: Optional[str] = None
        self._session_count = 0  # incremented on each new session; 0 until the first request
        self._encrypted_context: Optional[str] = None
        self._generation = 0  # incremented on each new session and on the first context
        self._served_generation = 0  # generation the shared credentials belong to

        # Single flight: one fetch at a time, process-wide.
        self._fetch_lock = threading.RLock()
        self._client: Optional[Any] = None
        self._base_provider: Optional[CredentialProvider] = None
        self._base_credentials: Optional[Credentials] = None
        self._base_session_count = 0  # session the execution role credentials were read in
        self._refresh_token: Optional[str] = None
        self._refresh_token_expiration: Optional[datetime.datetime] = None
        # Set while the service does not support the operation; see _fetch_metadata.
        self._unavailable_until: Optional[datetime.datetime] = None
        self._unavailable_backoff = 0.0
        # Set when a request's context could not be recorded; credentials fail until one is.
        self._capture_failed = False
        self._expiry_by_access_key: "OrderedDict[str, datetime.datetime]" = OrderedDict()

        self._credentials_lock = threading.Lock()
        self._credentials: Optional[RefreshableCredentials] = None

    # -- request side --------------------------------------------------------

    def observe(self, session_id: Optional[str], encrypted_context: Optional[str] = None) -> bool:
        """Record the session of a request and its context, if any.

        Returns:
            True if this is the first context seen by the process.
        """
        with self._state_lock:
            first = encrypted_context is not None and self._encrypted_context is None
            if encrypted_context is not None:
                self._encrypted_context = encrypted_context
            new_session = self._session_count == 0 or session_id != self._session_id
            if new_session:
                self._session_id = session_id
                self._session_count += 1
            if new_session or first:
                self._generation += 1
            if encrypted_context is not None:
                self._capture_failed = False
            return first

    def capture_failed(self) -> None:
        """Make credential resolution fail until a request's context is recorded.

        Called when a request carried a context that could not be recorded, so its
        AWS calls fail rather than use credentials that are not its own.
        """
        with self._state_lock:
            self._capture_failed = True
            self._generation += 1

    @property
    def has_context(self) -> bool:
        """Whether a request has carried a workload identity context."""
        return self._encrypted_context is not None

    @property
    def unavailable(self) -> bool:
        """Whether the execution role credentials are served because the service does not support the operation."""
        return self._unavailable_until is not None

    # -- credentials side ----------------------------------------------------

    def credentials(self) -> Optional[RefreshableCredentials]:
        """Return the shared credentials, creating them on first use.

        Returns None when no credentials are available and no request has carried a
        workload identity context, so the credential chain continues as before.

        Raises:
            CredentialRetrievalError: If a context has been seen and decorated
                credentials cannot be obtained.
        """
        if self._credentials is not None:
            return self._credentials
        with self._credentials_lock:
            if self._credentials is None:
                metadata = self._fetch_metadata()
                if metadata is None:
                    return None
                kwargs: Dict[str, Any] = {}
                if _SUPPORTS_ACCOUNT_ID:
                    kwargs["account_id"] = metadata.get("account_id")
                self._credentials = RefreshableCredentials(
                    access_key=metadata["access_key"],
                    secret_key=metadata["secret_key"],
                    token=metadata["token"],
                    expiry_time=_parse_time(metadata["expiry_time"]),
                    refresh_using=self._refresh_metadata,
                    method=PROVIDER_METHOD,
                    time_fetcher=self._now,
                    advisory_timeout=ADVISORY_REFRESH_SECONDS,
                    mandatory_timeout=MANDATORY_REFRESH_SECONDS,
                    **kwargs,
                )
            return self._credentials

    def needs_exchange(self) -> bool:
        """Whether ``prepare`` would obtain credentials. Performs no I/O and takes no lock.

        True once a context has been seen and the shared credentials are missing,
        belong to an earlier session or context, or are due for refresh.
        """
        if self._capture_failed or not self.has_context:
            return False
        credentials = self._credentials
        return credentials is None or credentials.refresh_needed()

    def prepare(self) -> None:
        """Obtain decorated credentials now, unless valid ones are cached.

        Blocking. Issues, refreshes or re-issues as a use of the credentials would,
        so the next AWS call does not wait for them.

        Raises:
            CredentialRetrievalError: If decorated credentials cannot be obtained.
        """
        if not self.needs_exchange():
            return
        credentials = self.credentials()
        if credentials is not None:
            credentials.get_frozen_credentials()

    def frozen_credentials(self) -> Tuple[ReadOnlyCredentials, Optional[datetime.datetime]]:
        """Return a snapshot of the shared credentials and their expiry."""
        credentials = self.credentials()
        if credentials is None:
            raise CredentialRetrievalError(provider=PROVIDER_METHOD, error_msg="No credentials available")
        frozen = credentials.get_frozen_credentials()
        return frozen, self._expiry_by_access_key.get(frozen.access_key)

    def _now(self) -> datetime.datetime:
        """Clock of the shared credentials; runs ahead while a new session waits for credentials."""
        now = self._clock()
        if self._generation != self._served_generation:
            return now + _SWITCH_CLOCK_OFFSET
        return now

    def _refresh_metadata(self) -> Dict[str, Any]:
        metadata = self._fetch_metadata()
        if metadata is None:
            raise CredentialRetrievalError(provider=PROVIDER_METHOD, error_msg="No credentials available")
        return metadata

    def _fetch_metadata(self) -> Optional[Dict[str, Any]]:
        with self._fetch_lock:
            if self._capture_failed:
                raise CredentialRetrievalError(
                    provider=PROVIDER_METHOD, error_msg="The workload identity context of the request was not recorded"
                )
            if not self.has_context:
                return self._base_metadata()
            if self._unavailable_until is not None and self._clock() < self._unavailable_until:
                return self._base_metadata(self._unavailable_until)
            try:
                metadata = self._decorated_metadata()
            except _UnknownOperationError:
                return self._mark_unavailable()
            except CredentialRetrievalError:
                raise
            except Exception as e:
                raise CredentialRetrievalError(
                    provider=PROVIDER_METHOD, error_msg=f"Could not obtain workload identity credentials: {e}"
                ) from None
            if self._unavailable_until is not None:
                logger.warning("Workload identity credentials are available again")
                self._unavailable_until = None
                self._unavailable_backoff = 0.0
            return metadata

    def _mark_unavailable(self) -> Optional[Dict[str, Any]]:
        """Serve the execution role credentials and try the exchange again after a growing backoff.

        The service answers this way where the operation is not supported, for
        example where the feature is not enabled; the agent then keeps working with
        its execution role credentials. Must be called with the fetch lock held.
        """
        self._unavailable_backoff = min(
            _UNAVAILABLE_MAX_BACKOFF_SECONDS,
            max(_UNAVAILABLE_INITIAL_BACKOFF_SECONDS, self._unavailable_backoff * 2),
        )
        # Warn on the first fallback only; the recovery warns too, see _fetch_metadata.
        log = logger.warning if self._unavailable_until is None else logger.debug
        log(
            "Workload identity credentials are not available; using the execution role credentials "
            "and trying again in %d seconds",
            self._unavailable_backoff,
        )
        self._unavailable_until = self._clock() + datetime.timedelta(seconds=self._unavailable_backoff)
        return self._base_metadata(self._unavailable_until)

    def _base_metadata(self, retry_at: Optional[datetime.datetime] = None) -> Optional[Dict[str, Any]]:
        """Return the execution role credentials as metadata.

        Args:
            retry_at: When set, the credentials are reported to expire so that they
                are refreshed from this time on.
        """
        with self._state_lock:
            generation = self._generation
        credentials = self._load_base_credentials()
        if credentials is None:
            return None
        frozen = credentials.get_frozen_credentials()
        if retry_at is not None:
            # A refresh is attempted once fewer than ADVISORY seconds remain.
            expiry = retry_at + datetime.timedelta(seconds=ADVISORY_REFRESH_SECONDS - 1)
        else:
            expiry = self._clock() + datetime.timedelta(seconds=BASE_REPORTED_LIFETIME_SECONDS)
        metadata = self._metadata(frozen.access_key, frozen.secret_key, frozen.token, expiry)
        metadata["account_id"] = getattr(frozen, "account_id", None)
        with self._state_lock:
            self._served_generation = generation
        return metadata

    def _decorated_metadata(self) -> Dict[str, Any]:
        for _ in range(_MAX_SESSION_CATCH_UP):
            with self._state_lock:
                generation = self._generation
                encrypted_context = self._encrypted_context
                new_session = generation != self._served_generation
            issued = self._obtain(encrypted_context, new_session)
            with self._state_lock:
                self._served_generation = generation
                caught_up = self._generation == generation
            if caught_up:
                break
        metadata = self._metadata(issued.access_key, issued.secret_key, issued.token, issued.expiration)
        metadata["account_id"] = _account_id_from_arn(issued.assumed_role_arn)
        return metadata

    def _obtain(self, encrypted_context: Optional[str], new_session: bool) -> _IssuedCredentials:
        if encrypted_context is None:
            raise CredentialRetrievalError(provider=PROVIDER_METHOD, error_msg="No workload identity context")
        client = self._get_client()
        issued: Optional[_IssuedCredentials] = None
        if not new_session and self._refresh_token_usable():
            try:
                issued = client.refresh(self._refresh_token)
                logger.debug("Refreshed workload identity credentials")
            except _InvalidRequestError:
                logger.debug("Refresh token rejected; requesting new workload identity credentials")
        if issued is None:
            issued = client.issue(encrypted_context)
            logger.debug("Obtained workload identity credentials")
        if issued.refresh_token:
            self._refresh_token = issued.refresh_token
            self._refresh_token_expiration = issued.refresh_token_expiration
        return issued

    def _refresh_token_usable(self) -> bool:
        if not self._refresh_token:
            return False
        if self._refresh_token_expiration is None:
            return True
        margin = datetime.timedelta(seconds=_REFRESH_TOKEN_EXPIRY_MARGIN_SECONDS)
        return self._clock() < self._refresh_token_expiration - margin

    def _metadata(self, access_key: str, secret_key: str, token: Optional[str], expiry: datetime.datetime) -> Dict:
        self._expiry_by_access_key[access_key] = expiry
        self._expiry_by_access_key.move_to_end(access_key)
        while len(self._expiry_by_access_key) > 4:
            self._expiry_by_access_key.popitem(last=False)
        return {"access_key": access_key, "secret_key": secret_key, "token": token, "expiry_time": expiry.isoformat()}

    def _load_base_credentials(self) -> Optional[Credentials]:
        """Return the execution role credentials, read again for each new session."""
        with self._fetch_lock:
            with self._state_lock:
                session_count = self._session_count
            if self._base_credentials is None or self._base_session_count != session_count:
                if self._base_provider is None:
                    self._base_provider = self._base_provider_factory()
                if self._base_provider is not None:
                    self._base_credentials = self._base_provider.load()
                    self._base_session_count = session_count
            return self._base_credentials

    def adopt_base_credentials(self, credentials: Credentials) -> Optional[RefreshableCredentials]:
        """Use already resolved execution role credentials as the base and return the shared credentials.

        Lets credentials resolved before the hook was installed be replaced by the
        shared credentials without reading the execution role credentials again.
        Has no effect on the base once credentials exist or a request was seen.
        """
        with self._fetch_lock:
            if self._credentials is None and self._base_credentials is None and self._session_count == 0:
                self._base_credentials = credentials
                self._base_session_count = 0
        return self.credentials()

    def _signing_credentials(self) -> ReadOnlyCredentials:
        credentials = self._load_base_credentials()
        if credentials is None:
            raise CredentialRetrievalError(
                provider=PROVIDER_METHOD, error_msg="Execution role credentials are not available"
            )
        frozen: ReadOnlyCredentials = credentials.get_frozen_credentials()
        return frozen

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = self._client_factory(self._signing_credentials)
        return self._client

    @staticmethod
    def _default_client(base_credentials: Callable[[], ReadOnlyCredentials]) -> _WorkloadIdentityCredentialsClient:
        session = botocore.session.Session()
        region = _region() or session.get_config_variable("region")
        if not region:
            raise CredentialRetrievalError(provider=PROVIDER_METHOD, error_msg="No AWS Region configured")
        return _WorkloadIdentityCredentialsClient(
            region, base_credentials, verify=session.get_config_variable("ca_bundle")
        )


class WorkloadIdentityCredentialProvider(CredentialProvider):
    """botocore credential provider that returns the process-wide workload identity credentials."""

    METHOD = PROVIDER_METHOD  # type: ignore[assignment]
    CANONICAL_NAME = PROVIDER_CANONICAL_NAME  # type: ignore[assignment]

    def __init__(self, manager: _WorkloadIdentityCredentialManager) -> None:
        """Initialize the provider. Performs no I/O."""
        super().__init__()
        self._manager = manager

    def load(self) -> Optional[RefreshableCredentials]:
        """Return the shared credentials, or None to let the chain continue."""
        return self._manager.credentials()


# ---------------------------------------------------------------------------
# Process-wide wiring
# ---------------------------------------------------------------------------

_manager = _WorkloadIdentityCredentialManager()
_endpoint = CredentialsEndpoint(_manager.frozen_credentials)

_install_lock = threading.Lock()
_install_done = threading.Event()
_hook_installed = threading.Event()
_endpoint_lock = threading.Lock()
_endpoint_ready = threading.Event()  # started, or not needed because the application set container credentials
_client_check_done = threading.Event()
_exchange_lock = threading.Lock()
_exchange_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
_exchange_future: "Optional[concurrent.futures.Future[None]]" = None


def _parse_version(version: str) -> Optional[Tuple[int, ...]]:
    try:
        return tuple(int(part) for part in version.split(".")[:3])
    except ValueError:
        return None


def _unsupported_reason() -> Optional[str]:
    """Return why the in-process hook cannot be installed, or None if it can."""
    version = _parse_version(botocore.__version__)
    if version is None or not (_MIN_BOTOCORE_VERSION <= version < _MAX_BOTOCORE_VERSION):
        return f"botocore {botocore.__version__} is outside the supported range"
    factory = getattr(botocore.credentials, "create_credential_resolver", None)
    if not callable(factory):
        return "botocore.credentials.create_credential_resolver is not available"
    try:
        parameters = list(inspect.signature(factory).parameters)
    except (TypeError, ValueError):
        return "create_credential_resolver has an unexpected signature"
    if parameters[:3] != ["session", "cache", "region_name"]:
        return "create_credential_resolver has an unexpected signature"
    try:
        resolver = factory(botocore.session.Session())
    except Exception as e:
        return f"the default credential chain could not be built ({type(e).__name__})"
    try:
        resolver.get_provider(_INSTANCE_METADATA_METHOD)
    except Exception as e:
        return f"the default credential chain has no '{_INSTANCE_METADATA_METHOD}' provider ({type(e).__name__})"
    if not callable(getattr(resolver, "insert_before", None)):
        return "the credential resolver does not support insert_before"
    return None


def _insert_provider(resolver: Any) -> None:
    """Insert the provider ahead of the instance metadata provider, leaving the rest of the chain as is."""
    try:
        methods = [provider.METHOD for provider in resolver.providers]
        if PROVIDER_METHOD in methods or _INSTANCE_METADATA_METHOD not in methods:
            return
        # When the container variables point at our own endpoint, serve in-process
        # clients directly instead of through the endpoint.
        target = (
            _CONTAINER_METHOD
            if _endpoint.owns_container_environment() and _CONTAINER_METHOD in methods
            else _INSTANCE_METADATA_METHOD
        )
        resolver.insert_before(target, WorkloadIdentityCredentialProvider(_manager))
    except Exception:
        logger.debug("Could not add the workload identity credential provider; chain left unchanged", exc_info=True)


def _wrap_credential_resolver_factory() -> None:
    original = botocore.credentials.create_credential_resolver
    if getattr(original, "_bedrock_agentcore_workload_identity", False):
        return

    @functools.wraps(original)
    def create_credential_resolver(session: Any, cache: Any = None, region_name: Any = None) -> Any:
        resolver = original(session, cache=cache, region_name=region_name)
        _insert_provider(resolver)
        return resolver

    create_credential_resolver._bedrock_agentcore_workload_identity = True  # type: ignore[attr-defined]
    botocore.credentials.create_credential_resolver = create_credential_resolver


def _unwrap_credential_resolver_factory() -> None:
    factory = botocore.credentials.create_credential_resolver
    if getattr(factory, "_bedrock_agentcore_workload_identity", False):
        botocore.credentials.create_credential_resolver = getattr(factory, "__wrapped__")  # noqa: B009


def _self_test() -> None:
    resolver = botocore.session.Session().get_component("credential_provider")
    methods = [provider.METHOD for provider in resolver.providers]
    if PROVIDER_METHOD not in methods or methods.index(PROVIDER_METHOD) > methods.index(_INSTANCE_METADATA_METHOD):
        raise RuntimeError("provider missing from a new session's credential chain")


def _install_workload_identity_credentials() -> None:
    """Install the in-process credential hook when running on AgentCore Runtime.

    Idempotent and inert: no network calls and no credentials are read. Outside
    AgentCore Runtime it does nothing. If the hook cannot be installed, a warning is
    logged once and only the credentials endpoint is used.
    """
    if _install_done.is_set() or not _is_agentcore_runtime():
        return
    with _install_lock:
        if _install_done.is_set():
            return
        try:
            _install_hook()
        finally:
            # Set only once the outcome is final, so concurrent callers wait for it.
            _install_done.set()


def _install_hook() -> None:
    reason = _unsupported_reason()
    if reason is not None:
        logger.warning("Workload identity credentials will be served by the credentials endpoint only: %s", reason)
        return
    try:
        _wrap_credential_resolver_factory()
        _self_test()
    except Exception as e:
        _unwrap_credential_resolver_factory()
        logger.warning(
            "Workload identity credentials will be served by the credentials endpoint only: %s",
            type(e).__name__,
        )
        return
    _hook_installed.set()
    logger.debug("Workload identity credential provider installed")
    _adopt_default_session_credentials()


def _adopt_default_session_credentials() -> None:
    """Point boto3's default session at the shared credentials if it resolved execution role credentials.

    botocore caches the credentials a session resolves, so without this, clients
    created from boto3's default session after this point would keep the execution
    role credentials. Only credentials from the instance metadata service, where
    AgentCore Runtime provides the execution role credentials, are replaced:
    credentials the application configured (environment variables, profiles,
    explicit keys, container credentials) keep precedence. The session itself, with
    its Region and profile, is kept. Makes no network call: the credentials already
    resolved become the execution role credentials of the shared credentials.

    Relies on ``boto3.Session._session`` and ``botocore.session.Session._credentials``
    (verified with boto3 1.43 and botocore 1.33 to 1.43). Anything unexpected leaves
    the session as is and logs a warning; never raises.
    """
    boto3 = sys.modules.get("boto3")
    session = getattr(boto3, "DEFAULT_SESSION", None) if boto3 is not None else None
    if session is None:
        return
    try:
        botocore_session = session._session
        resolved = botocore_session._credentials
        if resolved is None:
            return  # not resolved yet; they will go through the provider
        if getattr(resolved, "method", None) != _INSTANCE_METADATA_METHOD:
            return  # configured by the application; keeps precedence over the provider
        if not isinstance(resolved, Credentials):
            raise TypeError("unexpected credentials type")
        shared = _manager.adopt_base_credentials(resolved)
        if shared is None:
            raise ValueError("no shared credentials")
        botocore_session._credentials = shared
        logger.debug("boto3's default session now uses the workload identity credentials")
    except Exception as e:
        logger.warning(
            "boto3's default session resolved its credentials before bedrock_agentcore was imported and could "
            "not be updated (%s); boto3 clients created from it keep using the execution role credentials. "
            "Import bedrock_agentcore before creating boto3 clients.",
            type(e).__name__,
        )


def _services_of_clients_with_execution_role_credentials() -> List[str]:
    """Return the services of existing boto3 clients that sign with credentials resolved without the provider."""
    services = set()
    for obj in gc.get_objects():
        if isinstance(obj, BaseClient):
            credentials = getattr(getattr(obj, "_request_signer", None), "_credentials", None)
            if getattr(credentials, "method", None) == _INSTANCE_METADATA_METHOD:
                services.add(obj.meta.service_model.service_name)
    return sorted(services)


def _warn_about_clients_with_execution_role_credentials() -> None:
    """Warn once if boto3 clients created before the hook was installed sign with the execution role credentials.

    Best effort; never raises. Runs once, off the event loop, when the first
    context is exchanged.
    """
    if _client_check_done.is_set():
        return
    try:
        if not _hook_installed.is_set():
            return  # checked again on a later request
        _client_check_done.set()
        services = _services_of_clients_with_execution_role_credentials()
        if services:
            logger.warning(
                "boto3 clients created before bedrock_agentcore was imported keep using the execution role "
                "credentials (services: %s). Import bedrock_agentcore before creating boto3 clients.",
                ", ".join(services),
            )
    except Exception as e:
        logger.debug("Could not check existing boto3 clients: %s", type(e).__name__)


class WorkloadIdentityContextError(RuntimeError):
    """A request carried a workload identity context that could not be put to use.

    The request is failed rather than served with the execution role credentials;
    the next request tries again. The message never contains the context.
    """


def _start_endpoint() -> None:
    """Start the credentials endpoint once. Raises on failure, so the next request tries again."""
    if _endpoint_ready.is_set():
        return
    with _endpoint_lock:
        if _endpoint_ready.is_set():
            return
        _endpoint.start()
        _endpoint_ready.set()


_WORKLOAD_IDENTITY_CONTEXT_HEADER_LOWER = WORKLOAD_IDENTITY_CONTEXT_HEADER.lower()


def _read_workload_identity_context(headers: Mapping[str, str]) -> Optional[str]:
    """Return the workload identity context header of a request, matched case-insensitively."""
    value = headers.get(WORKLOAD_IDENTITY_CONTEXT_HEADER)
    if value is None:
        value = next((v for k, v in headers.items() if k.lower() == _WORKLOAD_IDENTITY_CONTEXT_HEADER_LOWER), None)
    return value or None


def _capture_workload_identity_context(encrypted_context: Optional[str], session_id: Optional[str]) -> None:
    """Record the request's session and workload identity context, if any, for the process.

    Called for every request the app receives, with the value of the workload
    identity context header. Performs no I/O. Does nothing outside AgentCore
    Runtime. The context is never logged.

    Fails closed: if a context is present and cannot be recorded, or the
    credentials endpoint cannot be started, ``WorkloadIdentityContextError`` is
    raised so the request fails, and credential resolution fails until a later
    request's context is recorded.
    """
    if not _is_agentcore_runtime():
        return
    encrypted_context = encrypted_context or None
    try:
        _install_workload_identity_credentials()
    except Exception as e:
        logger.warning("Could not install the workload identity credential provider: %s", type(e).__name__)
    try:
        first = _manager.observe(session_id, encrypted_context)
    except Exception as e:
        if encrypted_context is None:
            logger.warning("Could not record the session of the request: %s", type(e).__name__)
            return
        logger.error("Could not record the workload identity context of the request: %s", type(e).__name__)
        _manager.capture_failed()
        raise WorkloadIdentityContextError("Could not record the workload identity context") from None
    if first:
        logger.debug("Workload identity context received; decorating AWS credentials")
    if _manager.has_context:
        try:
            _start_endpoint()
        except Exception as e:
            logger.error("Could not start the credentials endpoint: %s", type(e).__name__)
            raise WorkloadIdentityContextError("Could not start the credentials endpoint") from None


def _prepare_workload_identity_credentials() -> None:
    """Obtain workload identity credentials now if a request has carried a context and none are cached.

    Blocking; see ``_aprepare_workload_identity_credentials`` for the request path.

    Raises:
        CredentialRetrievalError: If decorated credentials cannot be obtained.
    """
    if not _is_agentcore_runtime():
        return
    try:
        _manager.prepare()
    finally:
        if _manager.has_context:
            _warn_about_clients_with_execution_role_credentials()


def _submit_exchange() -> "concurrent.futures.Future[None]":
    """Return the exchange in flight, starting one if none is.

    At most one exchange runs in the background, so requests that arrive while a
    previous one is still running, for example after it exceeded the budget, wait
    for it instead of starting more.
    """
    global _exchange_executor, _exchange_future
    with _exchange_lock:
        if _exchange_future is None or _exchange_future.done():
            if _exchange_executor is None:
                _exchange_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="bedrock-agentcore-workload-identity"
                )
            future = _exchange_executor.submit(_prepare_workload_identity_credentials)
            # Consume the outcome, so an exchange that finishes after its request gave up is not reported.
            future.add_done_callback(lambda f: f.cancelled() or f.exception())
            _exchange_future = future
        return _exchange_future


async def _aprepare_workload_identity_credentials() -> None:
    """Obtain workload identity credentials before the handler runs, without blocking the event loop.

    Returns at once when valid credentials are cached, so most requests make no
    call and do not leave the event loop. Otherwise waits at most
    ``_PREPARE_BUDGET_SECONDS`` for the exchange, which runs in a worker thread.

    Raises:
        WorkloadIdentityContextError: If the exchange fails or does not finish in
            time. The request is failed rather than run without its credentials; an
            exchange that is still running carries on and later requests wait for it.
    """
    try:
        if not _is_agentcore_runtime() or not _manager.needs_exchange():
            return
    except Exception:
        return
    exchange = _submit_exchange()
    try:
        await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(exchange)), timeout=_PREPARE_BUDGET_SECONDS)
    except asyncio.TimeoutError:
        logger.warning("Workload identity credentials were not obtained within %d seconds", _PREPARE_BUDGET_SECONDS)
        raise WorkloadIdentityContextError("Workload identity credentials were not obtained in time") from None
    except Exception as e:
        logger.warning("Could not obtain workload identity credentials: %s", type(e).__name__)
        raise WorkloadIdentityContextError("Could not obtain workload identity credentials") from None
