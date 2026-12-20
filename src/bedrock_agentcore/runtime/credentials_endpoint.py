"""Loopback credentials endpoint for processes outside the agent's Python interpreter.

Serves credentials in the container credentials format that the AWS SDKs and the
AWS CLI read through ``AWS_CONTAINER_CREDENTIALS_FULL_URI`` and
``AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE``. Child processes inherit both variables,
so tools they start (the AWS CLI, other AWS SDKs, async SDK wrappers that build their
own credential chain) use the same credentials as the agent itself.

The endpoint:

* binds to ``127.0.0.1`` on a random port and runs on its own daemon thread;
* requires an authorization token generated from OS entropy when it starts, kept in
  a file readable only by the current user in a private directory;
* is not started when the application already configured container credentials.
"""

import datetime
import hmac
import json
import logging
import os
import secrets
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from botocore.credentials import ReadOnlyCredentials

logger = logging.getLogger(__name__)

FULL_URI_ENV = "AWS_CONTAINER_CREDENTIALS_FULL_URI"
RELATIVE_URI_ENV = "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"
AUTH_TOKEN_ENV = "AWS_CONTAINER_AUTHORIZATION_TOKEN"  # nosec
AUTH_TOKEN_FILE_ENV = "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"  # nosec
_CONTAINER_ENV_PREFIXES = ("AWS_CONTAINER_CREDENTIALS_", "AWS_CONTAINER_AUTHORIZATION_TOKEN")

ENDPOINT_PATH = "/credentials"
_LOOPBACK_HOST = "127.0.0.1"

# Credentials served here are reported as expiring no later than this many seconds
# from now, so that clients in other processes come back periodically and pick up
# credentials for a new session. AWS SDKs refresh container credentials ahead of
# their expiry; botocore starts 15 minutes before it.
MAX_REPORTED_LIFETIME_SECONDS = 20 * 60

CredentialsSource = Callable[[], Tuple[ReadOnlyCredentials, Optional[datetime.datetime]]]


def _format_time(value: datetime.datetime) -> str:
    return value.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def container_credentials_configured(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Return True if any container credentials variable is set."""
    names: Mapping[str, str] = os.environ if environ is None else environ
    return any(name.startswith(_CONTAINER_ENV_PREFIXES) for name in names)


class CredentialsEndpoint:
    """A loopback HTTP endpoint that serves credentials from ``credentials_source``.

    Args:
        credentials_source: Called on every authorized request. Returns the current
            credentials and their expiry. Exceptions are reported to the caller as
            HTTP 503 and the credentials are never included in an error.
    """

    def __init__(self, credentials_source: CredentialsSource) -> None:
        """Create the endpoint without starting it."""
        self._credentials_source = credentials_source
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._token: Optional[bytes] = None
        self._token_dir: Optional[str] = None
        self.url: Optional[str] = None
        self.token_file: Optional[str] = None

    @property
    def running(self) -> bool:
        """Whether the endpoint is serving."""
        return self._server is not None

    def owns_container_environment(self) -> bool:
        """Return True if the container credentials variables point at this endpoint."""
        return self.url is not None and os.environ.get(FULL_URI_ENV) == self.url

    def start(self) -> bool:
        """Start serving and point the container credentials variables at the endpoint.

        Returns:
            True if the endpoint is running, False if it was not started because the
            application already configured container credentials.
        """
        with self._lock:
            if self._server is not None:
                return True
            if container_credentials_configured():
                logger.info("Container credentials are already configured; not starting the credentials endpoint")
                return False

            token = secrets.token_hex(32)
            token_dir = tempfile.mkdtemp(prefix="bedrock-agentcore-credentials-")
            server: Optional[ThreadingHTTPServer] = None
            try:
                token_file = os.path.join(token_dir, "token")
                fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(token)

                server = ThreadingHTTPServer((_LOOPBACK_HOST, 0), self._handler_class())
                server.daemon_threads = True
                thread = threading.Thread(
                    target=server.serve_forever, name="bedrock-agentcore-credentials-endpoint", daemon=True
                )
                thread.start()
            except Exception:
                # Do not leave the socket or the token behind when the endpoint could not start.
                if server is not None:
                    server.server_close()
                shutil.rmtree(token_dir, ignore_errors=True)
                raise

            self._token = token.encode()
            self._token_dir = token_dir
            self._server = server
            self._thread = thread
            self.token_file = token_file
            self.url = f"http://{_LOOPBACK_HOST}:{server.server_address[1]}{ENDPOINT_PATH}"
            os.environ[AUTH_TOKEN_FILE_ENV] = token_file
            os.environ[FULL_URI_ENV] = self.url
            logger.debug("Credentials endpoint started")
            return True

    def stop(self) -> None:
        """Stop serving, remove the token file and unset the variables this endpoint set."""
        with self._lock:
            if self._server is None:
                return
            if os.environ.get(FULL_URI_ENV) == self.url:
                os.environ.pop(FULL_URI_ENV, None)
            if os.environ.get(AUTH_TOKEN_FILE_ENV) == self.token_file:
                os.environ.pop(AUTH_TOKEN_FILE_ENV, None)
            self._server.shutdown()
            self._server.server_close()
            if self._thread is not None:
                self._thread.join(timeout=5)
            if self._token_dir is not None:
                shutil.rmtree(self._token_dir, ignore_errors=True)
            self._server = None
            self._thread = None
            self._token = None
            self._token_dir = None
            self.url = None
            self.token_file = None

    def _is_authorized(self, value: Optional[str]) -> bool:
        token = self._token
        return token is not None and value is not None and hmac.compare_digest(value.encode(), token)

    def _response(self) -> Tuple[int, Dict[str, Any]]:
        try:
            credentials, expiry = self._credentials_source()
        except Exception as e:
            logger.warning("Credentials endpoint could not provide credentials: %s", type(e).__name__)
            return 503, {"Code": "CredentialsUnavailable", "Message": "Credentials are not available"}
        latest = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
            seconds=MAX_REPORTED_LIFETIME_SECONDS
        )
        body: Dict[str, Any] = {
            "AccessKeyId": credentials.access_key,
            "SecretAccessKey": credentials.secret_key,
            "Token": credentials.token,
            "Expiration": _format_time(min(expiry, latest) if expiry is not None else latest),
        }
        account_id = getattr(credentials, "account_id", None)
        if account_id:
            body["AccountId"] = account_id
        return 200, body

    def _handler_class(self) -> type:
        endpoint = self

        class _Handler(BaseHTTPRequestHandler):
            def _send(self, status: int, body: Dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.split("?", 1)[0] != ENDPOINT_PATH:
                    self._send(404, {"Code": "NotFound", "Message": "Not found"})
                    return
                if not endpoint._is_authorized(self.headers.get("Authorization")):
                    self._send(401, {"Code": "Unauthorized", "Message": "Missing or invalid authorization token"})
                    return
                status, body = endpoint._response()
                self._send(status, body)

            def log_message(self, format: str, *args: Any) -> None:
                # Request lines and headers are never logged.
                pass

        return _Handler
