"""End-to-end test of workload identity credentials against local fakes.

Runs an agent app with the in-process hook installed against:

* a fake instance metadata service that hands out the execution role credentials;
* a fake data plane that implements GetIAMWorkloadIdentityCredentials and checks
  that requests are signed with the execution role credentials;
* a fake AWS service that records which access key signed each request.

No real AWS calls are made.
"""

import datetime
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import boto3
import botocore.credentials
import pytest
from starlette.testclient import TestClient

import bedrock_agentcore.runtime.workload_identity_credentials as wic
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from bedrock_agentcore.runtime.credentials_endpoint import CredentialsEndpoint
from bedrock_agentcore.runtime.models import (
    AGENTCORE_RUNTIME_EXECUTION_ENV,
    SESSION_HEADER,
    WORKLOAD_IDENTITY_CONTEXT_HEADER,
)

BASE_ACCESS_KEY = "ASIABASEEXECROLE"
ROLE_ARN = "arn:aws:sts::111122223333:assumed-role/agent-role/session"


def _iso(seconds):
    value = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


class _Server:
    def __init__(self, handler):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class _Quiet(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, status, body, content_type="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _access_key(authorization):
    return authorization.split("Credential=", 1)[1].split("/", 1)[0] if authorization else None


@pytest.fixture
def fake_imds():
    class Handler(_Quiet):
        def do_PUT(self):
            self._send(200, b"imds-session-token", "text/plain")

        def do_GET(self):
            if self.path == "/latest/meta-data/iam/security-credentials/":
                self._send(200, b"execution-role", "text/plain")
            elif self.path == "/latest/meta-data/iam/security-credentials/execution-role":
                self._send(
                    200,
                    {
                        "Code": "Success",
                        "AccessKeyId": BASE_ACCESS_KEY,
                        "SecretAccessKey": "base-secret",
                        "Token": "base-token",
                        "Expiration": _iso(6 * 3600),
                    },
                )
            else:
                self._send(404, {})

    server = _Server(Handler)
    yield server
    server.stop()


@pytest.fixture
def fake_data_plane():
    state = {"calls": [], "count": 0, "lock": threading.Lock()}

    class Handler(_Quiet):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            signer = _access_key(self.headers.get("Authorization"))
            if self.path != "/identities/GetIAMWorkloadIdentityCredentials" or signer != BASE_ACCESS_KEY:
                self._send(403, {"__type": "AccessDeniedException"})
                return
            mode = body["mode"]
            with state["lock"]:
                state["count"] += 1
                n = state["count"]
                if "issue" in mode:
                    context = mode["issue"]["encryptedContext"]
                    state["calls"].append(("issue", context))
                else:
                    context = mode["refresh"]["refreshToken"].split(":", 1)[1]
                    state["calls"].append(("refresh", mode["refresh"]["refreshToken"]))
            self._send(
                200,
                {
                    "credentials": {
                        "accessKeyId": f"ASIA{context.upper()}N{n}",
                        "secretAccessKey": f"secret-{n}",
                        "sessionToken": f"token-{n}",
                        "expiration": _iso(3600),
                    },
                    "assumedRoleArn": ROLE_ARN,
                    "refreshToken": f"refresh-{n}:{context}",
                    "refreshTokenExpiration": _iso(8 * 3600),
                },
            )

    server = _Server(Handler)
    server.state = state
    yield server
    server.stop()


@pytest.fixture
def fake_aws_service():
    signers = []

    class Handler(_Quiet):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            signers.append(_access_key(self.headers.get("Authorization")))
            self._send(
                200,
                b"<GetCallerIdentityResponse><GetCallerIdentityResult><Arn>"
                + ROLE_ARN.encode()
                + b"</Arn><UserId>x</UserId><Account>111122223333</Account>"
                b"</GetCallerIdentityResult></GetCallerIdentityResponse>",
                "text/xml",
            )

    server = _Server(Handler)
    server.signers = signers
    yield server
    server.stop()


@pytest.fixture
def agentcore_runtime(monkeypatch, tmp_path, fake_imds, fake_data_plane):
    for name in list(os.environ):
        if name.startswith(
            ("AWS_CONTAINER_", "AWS_ACCESS_KEY", "AWS_SECRET", "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_EC2_METADATA")
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_EXECUTION_ENV", AGENTCORE_RUNTIME_EXECUTION_ENV)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", fake_imds.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    manager = wic._WorkloadIdentityCredentialManager(
        client_factory=lambda signer: wic._WorkloadIdentityCredentialsClient(
            "us-west-2", signer, endpoint_url=fake_data_plane.url
        )
    )
    endpoint = CredentialsEndpoint(manager.frozen_credentials)
    monkeypatch.setattr(wic, "_manager", manager)
    monkeypatch.setattr(wic, "_endpoint", endpoint)
    monkeypatch.setattr(wic, "_install_done", threading.Event())
    monkeypatch.setattr(wic, "_hook_installed", threading.Event())
    monkeypatch.setattr(wic, "_endpoint_attempted", threading.Event())
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
    original = botocore.credentials.create_credential_resolver
    yield endpoint
    endpoint.stop()
    botocore.credentials.create_credential_resolver = original


CHILD = """
import botocore.session
print(botocore.session.Session().get_credentials().get_frozen_credentials().access_key)
"""


@pytest.mark.integration
class TestWorkloadIdentityCredentialsIntegration:
    def test_agent_calls_use_session_workload_identity(self, agentcore_runtime, fake_data_plane, fake_aws_service):
        wic._install_workload_identity_credentials()
        assert wic._hook_installed.is_set()

        # Created at startup, before any request: bound to the shared credentials.
        startup_client = boto3.client("sts", region_name="us-west-2", endpoint_url=fake_aws_service.url)
        startup_client.get_caller_identity()
        assert fake_aws_service.signers == [BASE_ACCESS_KEY]

        app = BedrockAgentCoreApp()

        @app.entrypoint
        def handler(payload):
            startup_client.get_caller_identity()
            kwargs = {"region_name": "us-west-2", "endpoint_url": fake_aws_service.url}
            boto3.client("sts", **kwargs).get_caller_identity()
            boto3.Session().client("sts", **kwargs).get_caller_identity()
            child = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=60)
            return {"child": child.stdout.strip()}

        client = TestClient(app)

        response = client.post(
            "/invocations", json={}, headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctxa"}
        )
        assert response.status_code == 200
        assert fake_aws_service.signers[1:] == ["ASIACTXAN1"] * 3
        assert response.json()["child"] == "ASIACTXAN1"

        # Same session, next request: no new call to the data plane.
        response = client.post(
            "/invocations", json={}, headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctxa"}
        )
        assert fake_aws_service.signers[4:] == ["ASIACTXAN1"] * 3
        assert fake_data_plane.state["calls"] == [("issue", "ctxa")]

        # New session: everything switches to the new session's credentials.
        response = client.post(
            "/invocations", json={}, headers={SESSION_HEADER: "s2", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctxb"}
        )
        assert response.status_code == 200
        assert fake_aws_service.signers[7:] == ["ASIACTXBN2"] * 3
        assert response.json()["child"] == "ASIACTXBN2"
        assert fake_data_plane.state["calls"] == [("issue", "ctxa"), ("issue", "ctxb")]

    def test_endpoint_only_when_hook_unavailable(self, agentcore_runtime, fake_data_plane):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(wic, "_unsupported_reason", lambda: "unsupported")
            wic._install_workload_identity_credentials()
        assert not wic._hook_installed.is_set()

        wic._capture_workload_identity_context({WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctxc"}, "s1")
        assert agentcore_runtime.running
        credentials = boto3.Session().get_credentials()
        assert credentials.method == "container-role"
        assert credentials.get_frozen_credentials().access_key == "ASIACTXCN1"
