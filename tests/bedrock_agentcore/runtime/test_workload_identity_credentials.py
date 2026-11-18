"""Tests for workload identity credentials on AgentCore Runtime."""

import asyncio
import concurrent.futures
import contextvars
import datetime
import json
import logging
import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import boto3
import botocore.credentials
import botocore.session
import pytest
from botocore.credentials import Credentials
from botocore.exceptions import (
    ConnectTimeoutError,
    CredentialRetrievalError,
    EndpointConnectionError,
    ProxyConnectionError,
)
from starlette.requests import Request
from starlette.testclient import TestClient

import bedrock_agentcore.runtime.workload_identity_credentials as wic
from bedrock_agentcore.runtime import BedrockAgentCoreApp, BedrockAgentCoreContext
from bedrock_agentcore.runtime.credentials_endpoint import (
    FULL_URI_ENV,
    CredentialsEndpoint,
)
from bedrock_agentcore.runtime.models import (
    AGENTCORE_RUNTIME_EXECUTION_ENV,
    SESSION_HEADER,
    WORKLOAD_IDENTITY_CONTEXT_HEADER,
    is_forwardable_header,
)

T0 = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
ROLE_ARN = "arn:aws:sts::111122223333:assumed-role/agent-role/session"


class FakeClock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += datetime.timedelta(seconds=seconds)


class FakeClient:
    """Stands in for the data plane client; numbers the credentials it hands out."""

    def __init__(self, clock, lifetime=3600, refresh_lifetime=8 * 3600):
        self.clock = clock
        self.lifetime = lifetime
        self.refresh_lifetime = refresh_lifetime
        self.calls = []
        self.errors = []  # exceptions raised by the next calls, in order
        self.delay = 0.0
        self._lock = threading.Lock()
        self._count = 0

    def _next(self, kind, value):
        with self._lock:
            self.calls.append((kind, value))
            if self.errors:
                raise self.errors.pop(0)
            self._count += 1
            n = self._count
        if self.delay:
            time.sleep(self.delay)
        return wic._IssuedCredentials(
            access_key=f"ASIADECORATED{n}",
            secret_key=f"secret{n}",
            token=f"token{n}",
            expiration=self.clock() + datetime.timedelta(seconds=self.lifetime),
            assumed_role_arn=ROLE_ARN,
            refresh_token=f"refresh{n}",
            refresh_token_expiration=self.clock() + datetime.timedelta(seconds=self.refresh_lifetime),
        )

    def issue(self, encrypted_context):
        return self._next("issue", encrypted_context)

    def refresh(self, refresh_token):
        return self._next("refresh", refresh_token)


class FakeBaseProvider:
    METHOD = "iam-role"

    def __init__(self, credentials=None):
        self.credentials = credentials
        self.loads = 0

    def load(self):
        self.loads += 1
        return self.credentials


class SessionBaseProvider(FakeBaseProvider):
    """Numbers the execution role credentials it reads, as a new session would see new ones."""

    def load(self):
        self.loads += 1
        return Credentials(f"AKIABASE{self.loads}", f"basesecret{self.loads}", f"basetoken{self.loads}")


BASE = Credentials("AKIABASE", "basesecret", "basetoken")


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def client(clock):
    return FakeClient(clock)


@pytest.fixture
def base_provider():
    return FakeBaseProvider(BASE)


@pytest.fixture
def manager(client, base_provider, clock):
    return wic._WorkloadIdentityCredentialManager(
        client_factory=lambda _signer: client, base_provider_factory=lambda: base_provider, clock=clock
    )


@pytest.fixture
def runtime(monkeypatch, manager, tmp_path):
    """AgentCore Runtime environment with fresh process-wide state; the hook is not installed yet."""
    for name in list(os.environ):
        if name.startswith(("AWS_CONTAINER_", "AWS_ACCESS_KEY", "AWS_SECRET", "AWS_SESSION_TOKEN", "AWS_PROFILE")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_EXECUTION_ENV", AGENTCORE_RUNTIME_EXECUTION_ENV)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    endpoint = CredentialsEndpoint(manager.frozen_credentials)
    monkeypatch.setattr(wic, "_manager", manager)
    monkeypatch.setattr(wic, "_endpoint", endpoint)
    monkeypatch.setattr(wic, "_install_done", threading.Event())
    monkeypatch.setattr(wic, "_hook_installed", threading.Event())
    monkeypatch.setattr(wic, "_endpoint_ready", threading.Event())
    monkeypatch.setattr(wic, "_client_check_done", threading.Event())
    monkeypatch.setattr(wic, "_exchange_future", None)
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
    original = botocore.credentials.create_credential_resolver
    yield SimpleNamespace(manager=manager, endpoint=endpoint)
    endpoint.stop()
    wic._unwrap_credential_resolver_factory()
    botocore.credentials.create_credential_resolver = original


def _methods(resolver):
    return [p.METHOD for p in resolver.providers]


def _new_session_credentials():
    return botocore.session.Session().get_credentials()


# ---------------------------------------------------------------------------
# Header capture
# ---------------------------------------------------------------------------


class TestHeaderCapture:
    def test_header_is_not_forwarded_to_agent_code(self):
        assert is_forwardable_header(WORKLOAD_IDENTITY_CONTEXT_HEADER) is False

    def test_records_context_and_starts_endpoint_once(self, runtime):
        with patch.object(runtime.endpoint, "start", return_value=True) as start:
            wic._capture_workload_identity_context("ctx-1", "s1")
            wic._capture_workload_identity_context("ctx-2", "s1")
        assert runtime.manager.has_context
        assert runtime.manager._encrypted_context == "ctx-2"
        assert runtime.manager._generation == 1
        start.assert_called_once()

    def test_new_session_bumps_generation(self, runtime):
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
            wic._capture_workload_identity_context("ctx-2", "s2")
            wic._capture_workload_identity_context("ctx-3", "s2")
        assert runtime.manager._generation == 2

    def test_capture_installs_hook_as_backstop(self, runtime):
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        assert wic._hook_installed.is_set()

    def test_records_session_of_requests_without_header(self, runtime):
        with patch.object(runtime.endpoint, "start") as start:
            wic._capture_workload_identity_context(None, "s1")
            wic._capture_workload_identity_context(None, "s1")
            wic._capture_workload_identity_context(None, "s2")
        assert not runtime.manager.has_context
        assert runtime.manager._session_id == "s2"
        assert runtime.manager._generation == 2
        start.assert_not_called()

    def test_first_header_in_a_known_session_bumps_generation(self, runtime):
        with patch.object(runtime.endpoint, "start", return_value=True) as start:
            wic._capture_workload_identity_context(None, "s1")
            wic._capture_workload_identity_context("ctx-1", "s1")
        assert runtime.manager.has_context
        assert runtime.manager._generation == 2
        assert runtime.manager._session_count == 1
        start.assert_called_once()

    def test_ignores_header_outside_runtime(self, runtime, monkeypatch):
        monkeypatch.delenv("AWS_EXECUTION_ENV")
        with patch.object(runtime.endpoint, "start") as start:
            wic._capture_workload_identity_context("ctx-1", "s1")
        assert not runtime.manager.has_context
        start.assert_not_called()

    def test_capture_failure_with_context_fails_closed(self, runtime, caplog):
        with patch.object(runtime.manager, "observe", side_effect=RuntimeError("boom")):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                with pytest.raises(wic.WorkloadIdentityContextError) as excinfo:
                    wic._capture_workload_identity_context("ctx-secret", "s1")
        assert "ctx-secret" not in str(excinfo.value)
        assert any(r.levelno == logging.ERROR for r in caplog.records)
        assert "ctx-secret" not in caplog.text
        with pytest.raises(CredentialRetrievalError):
            runtime.manager.credentials()
        assert not runtime.manager.needs_exchange()

    def test_capture_failure_fails_existing_credentials_closed(self, runtime, client):
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        credentials = runtime.manager.credentials()
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        with patch.object(runtime.manager, "observe", side_effect=RuntimeError("boom")):
            with pytest.raises(wic.WorkloadIdentityContextError):
                wic._capture_workload_identity_context("ctx-2", "s2")
        with pytest.raises(CredentialRetrievalError):
            credentials.get_frozen_credentials()

    def test_next_recorded_context_recovers_from_capture_failure(self, runtime, client):
        with patch.object(runtime.manager, "observe", side_effect=RuntimeError("boom")):
            with pytest.raises(wic.WorkloadIdentityContextError):
                wic._capture_workload_identity_context("ctx-1", "s1")
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        assert runtime.manager.credentials().get_frozen_credentials().access_key == "ASIADECORATED1"

    def test_capture_failure_without_context_only_warns(self, runtime, caplog):
        with patch.object(runtime.manager, "observe", side_effect=RuntimeError("boom")):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                wic._capture_workload_identity_context(None, "s1")
        assert any(r.levelno == logging.WARNING for r in caplog.records)
        assert runtime.manager.credentials().get_frozen_credentials().access_key == "AKIABASE"

    def test_install_failure_does_not_stop_capture(self, runtime, caplog):
        with patch.object(wic, "_install_workload_identity_credentials", side_effect=RuntimeError("boom")):
            with patch.object(runtime.endpoint, "start", return_value=True):
                with caplog.at_level(logging.WARNING, logger=wic.__name__):
                    wic._capture_workload_identity_context("ctx-1", "s1")
        assert runtime.manager.has_context
        assert any("Could not install" in r.getMessage() for r in caplog.records)

    def test_endpoint_start_failure_fails_request_and_is_retried(self, runtime, caplog):
        with patch.object(runtime.endpoint, "start", side_effect=OSError("no socket")) as start:
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                with pytest.raises(wic.WorkloadIdentityContextError):
                    wic._capture_workload_identity_context("ctx-secret", "s1")
        assert start.call_count == 1
        assert "ctx-secret" not in caplog.text
        with patch.object(runtime.endpoint, "start", return_value=True) as start:
            wic._capture_workload_identity_context("ctx-secret", "s1")
            wic._capture_workload_identity_context("ctx-secret", "s1")
        start.assert_called_once()

    def test_endpoint_not_needed_is_not_retried(self, runtime):
        with patch.object(runtime.endpoint, "start", return_value=False) as start:
            wic._capture_workload_identity_context("ctx-1", "s1")
            wic._capture_workload_identity_context("ctx-1", "s1")
        start.assert_called_once()

    def test_capture_outside_runtime_is_a_no_op(self, runtime, monkeypatch):
        monkeypatch.delenv("AWS_EXECUTION_ENV")
        with patch.object(runtime.manager, "observe", side_effect=RuntimeError("boom")) as observe:
            wic._capture_workload_identity_context("ctx-1", "s1")
        observe.assert_not_called()
        assert not runtime.manager._capture_failed

    def test_http_invocation_captures_header(self):
        app = BedrockAgentCoreApp()

        @app.entrypoint
        def handler(payload):
            return {"ok": True}

        with patch("bedrock_agentcore.runtime.app._capture_workload_identity_context") as capture:
            response = TestClient(app).post(
                "/invocations",
                json={},
                headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"},
            )
        assert response.status_code == 200
        assert capture.call_args[0] == ("ctx-1", "s1")

    def test_websocket_captures_header(self):
        app = BedrockAgentCoreApp()

        @app.websocket
        async def handler(websocket, context):
            await websocket.accept()
            await websocket.send_text("hi")
            await websocket.close()

        with patch("bedrock_agentcore.runtime.app._capture_workload_identity_context") as capture:
            with TestClient(app).websocket_connect(
                "/ws", headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
            ) as ws:
                assert ws.receive_text() == "hi"
        assert capture.call_args[0] == ("ctx-1", "s1")

    def test_a2a_captures_header(self):
        from bedrock_agentcore.runtime.a2a import BedrockCallContextBuilder

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [
                (SESSION_HEADER.lower().encode(), b"s1"),
                (WORKLOAD_IDENTITY_CONTEXT_HEADER.lower().encode(), b"ctx-1"),
            ],
            "query_string": b"",
        }
        with patch("bedrock_agentcore.runtime.a2a._capture_workload_identity_context") as capture:
            BedrockCallContextBuilder().build(Request(scope))
        assert capture.call_args[0] == ("ctx-1", "s1")

    def test_ag_ui_captures_header(self):
        from bedrock_agentcore.runtime.ag_ui import AGUIApp

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/invocations",
            "headers": [
                (SESSION_HEADER.lower().encode(), b"s1"),
                (WORKLOAD_IDENTITY_CONTEXT_HEADER.lower().encode(), b"ctx-1"),
            ],
            "query_string": b"",
        }
        with patch("bedrock_agentcore.runtime.ag_ui._capture_workload_identity_context") as capture:
            AGUIApp()._build_request_context(Request(scope))
        assert capture.call_args[0] == ("ctx-1", "s1")


# ---------------------------------------------------------------------------
# Activation and guards
# ---------------------------------------------------------------------------


class TestActivation:
    def test_install_is_a_no_op_outside_runtime(self, runtime, monkeypatch):
        monkeypatch.delenv("AWS_EXECUTION_ENV")
        original = botocore.credentials.create_credential_resolver
        wic._install_workload_identity_credentials()
        assert botocore.credentials.create_credential_resolver is original
        assert not wic._install_done.is_set()

    def test_install_wraps_factory_once(self, runtime):
        original = botocore.credentials.create_credential_resolver
        wic._install_workload_identity_credentials()
        wrapped = botocore.credentials.create_credential_resolver
        wic._install_workload_identity_credentials()
        wic._wrap_credential_resolver_factory()
        assert botocore.credentials.create_credential_resolver is wrapped
        assert wrapped.__wrapped__ is original
        assert wic._hook_installed.is_set()

    def test_install_is_marked_done_only_once_finished(self, runtime):
        seen = []
        original = wic._self_test

        def self_test():
            seen.append(wic._install_done.is_set())
            original()

        with patch.object(wic, "_self_test", self_test):
            wic._install_workload_identity_credentials()
        assert seen == [False]
        assert wic._install_done.is_set()
        assert wic._hook_installed.is_set()

    def test_install_makes_no_network_calls_and_reads_no_credentials(self, runtime, base_provider, client):
        wic._install_workload_identity_credentials()
        assert base_provider.loads == 0
        assert client.calls == []

    def test_provider_sits_just_before_instance_metadata(self, runtime):
        wic._install_workload_identity_credentials()
        methods = _methods(botocore.session.Session().get_component("credential_provider"))
        assert methods.index(wic.PROVIDER_METHOD) == methods.index("iam-role") - 1
        assert methods.index("env") < methods.index(wic.PROVIDER_METHOD)
        assert methods.index("container-role") < methods.index(wic.PROVIDER_METHOD)

    def test_without_header_serves_base_credentials_with_short_expiry(self, runtime, client):
        wic._install_workload_identity_credentials()
        credentials = _new_session_credentials()
        assert credentials.method == wic.PROVIDER_METHOD
        assert credentials.get_frozen_credentials().access_key == "AKIABASE"
        assert credentials.refresh_needed(wic.BASE_REPORTED_LIFETIME_SECONDS + 1)
        assert not credentials.refresh_needed(wic.MANDATORY_REFRESH_SECONDS)
        assert client.calls == []

    def test_without_base_credentials_chain_continues(self, runtime, base_provider):
        base_provider.credentials = None
        wic._install_workload_identity_credentials()
        assert runtime.manager.credentials() is None
        provider = wic.WorkloadIdentityCredentialProvider(runtime.manager)
        assert provider.load() is None

    def test_with_profile_resolver_has_no_env_provider_but_still_gets_provider(self, runtime, tmp_path):
        (tmp_path / "config").write_text("[profile app]\nregion = us-west-2\n")
        wic._install_workload_identity_credentials()
        session = botocore.session.Session(profile="app")
        resolver = botocore.credentials.create_credential_resolver(session)
        assert "env" not in _methods(resolver)
        assert wic.PROVIDER_METHOD in _methods(resolver)


class TestGuards:
    def test_supported_botocore(self):
        assert wic._unsupported_reason() is None

    @pytest.mark.parametrize("version", ["1.33.1", "2.0.0", "garbage"])
    def test_unsupported_botocore_version(self, version):
        with patch.object(botocore, "__version__", version):
            assert "outside the supported range" in wic._unsupported_reason()

    def test_missing_factory(self, monkeypatch):
        monkeypatch.delattr(botocore.credentials, "create_credential_resolver")
        assert "not available" in wic._unsupported_reason()

    def test_unexpected_signature(self, monkeypatch):
        monkeypatch.setattr(botocore.credentials, "create_credential_resolver", lambda s: None)
        assert "unexpected signature" in wic._unsupported_reason()

    def test_uninspectable_signature(self, monkeypatch):
        monkeypatch.setattr(botocore.credentials, "create_credential_resolver", MagicMock())
        with patch("inspect.signature", side_effect=ValueError):
            assert "unexpected signature" in wic._unsupported_reason()

    def test_no_instance_metadata_provider(self, monkeypatch):
        def factory(session, cache=None, region_name=None):
            return botocore.credentials.CredentialResolver(providers=[botocore.credentials.EnvProvider()])

        monkeypatch.setattr(botocore.credentials, "create_credential_resolver", factory)
        assert "no 'iam-role' provider" in wic._unsupported_reason()

    def test_chain_cannot_be_built(self, monkeypatch):
        def factory(session, cache=None, region_name=None):
            raise RuntimeError("no")

        monkeypatch.setattr(botocore.credentials, "create_credential_resolver", factory)
        assert "could not be built" in wic._unsupported_reason()

    def test_resolver_without_insert_before(self, monkeypatch):
        resolver = MagicMock(spec=["get_provider"])

        def factory(session, cache=None, region_name=None):
            return resolver

        monkeypatch.setattr(botocore.credentials, "create_credential_resolver", factory)
        assert "insert_before" in wic._unsupported_reason()

    def test_unsupported_logs_once_and_leaves_botocore_alone(self, runtime, caplog):
        original = botocore.credentials.create_credential_resolver
        with patch.object(wic, "_unsupported_reason", return_value="reason"):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                wic._install_workload_identity_credentials()
                wic._install_workload_identity_credentials()
        assert botocore.credentials.create_credential_resolver is original
        assert len([r for r in caplog.records if "endpoint only" in r.getMessage()]) == 1
        assert not wic._hook_installed.is_set()

    def test_self_test_failure_unwraps(self, runtime, caplog):
        original = botocore.credentials.create_credential_resolver
        with patch.object(wic, "_self_test", side_effect=RuntimeError("no")):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                wic._install_workload_identity_credentials()
        assert botocore.credentials.create_credential_resolver is original
        assert any("endpoint only" in r.getMessage() for r in caplog.records)
        assert not wic._hook_installed.is_set()

    def test_self_test_detects_missing_provider(self):
        with pytest.raises(RuntimeError):
            wic._self_test()

    def test_insert_provider_leaves_chain_without_instance_metadata(self, runtime):
        resolver = botocore.credentials.CredentialResolver(providers=[botocore.credentials.EnvProvider()])
        wic._insert_provider(resolver)
        assert _methods(resolver) == ["env"]

    def test_insert_provider_is_idempotent(self, runtime):
        resolver = botocore.credentials.create_credential_resolver(botocore.session.Session())
        wic._insert_provider(resolver)
        wic._insert_provider(resolver)
        assert _methods(resolver).count(wic.PROVIDER_METHOD) == 1

    def test_insert_provider_swallows_errors(self, runtime):
        wic._insert_provider(object())

    def test_insert_before_container_provider_when_endpoint_is_ours(self, runtime):
        with patch.object(runtime.endpoint, "owns_container_environment", return_value=True):
            resolver = botocore.credentials.create_credential_resolver(botocore.session.Session())
            wic._insert_provider(resolver)
        methods = _methods(resolver)
        assert methods.index(wic.PROVIDER_METHOD) == methods.index("container-role") - 1

    def test_unwrap_without_wrap_is_a_no_op(self):
        original = botocore.credentials.create_credential_resolver
        wic._unwrap_credential_resolver_factory()
        assert botocore.credentials.create_credential_resolver is original


# ---------------------------------------------------------------------------
# Precedence
# ---------------------------------------------------------------------------


class TestPrecedence:
    def test_environment_credentials_win(self, runtime, monkeypatch):
        wic._install_workload_identity_credentials()
        runtime.manager.observe("s1", "ctx-1")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAENV")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "envsecret")
        credentials = _new_session_credentials()
        assert credentials.method == "env"
        assert credentials.access_key == "AKIAENV"

    def test_profile_credentials_win(self, runtime, monkeypatch, tmp_path):
        (tmp_path / "credentials").write_text("[app]\naws_access_key_id = AKIAPROFILE\naws_secret_access_key = s\n")
        wic._install_workload_identity_credentials()
        runtime.manager.observe("s1", "ctx-1")
        monkeypatch.setenv("AWS_PROFILE", "app")
        credentials = _new_session_credentials()
        assert credentials.access_key == "AKIAPROFILE"

    def test_explicit_keys_win(self, runtime):
        wic._install_workload_identity_credentials()
        runtime.manager.observe("s1", "ctx-1")
        session = boto3.Session(aws_access_key_id="AKIAEXPLICIT", aws_secret_access_key="s")
        assert session.get_credentials().access_key == "AKIAEXPLICIT"

    def test_customer_container_credentials_win(self, runtime, monkeypatch):
        monkeypatch.setenv(FULL_URI_ENV, "http://127.0.0.1:1/creds")
        wic._install_workload_identity_credentials()
        resolver = botocore.session.Session().get_component("credential_provider")
        methods = _methods(resolver)
        assert methods.index("container-role") < methods.index(wic.PROVIDER_METHOD)
        assert runtime.endpoint.start() is False


# ---------------------------------------------------------------------------
# Issue, refresh, re-issue
# ---------------------------------------------------------------------------


class TestIssueAndRefresh:
    def test_first_use_after_header_issues_with_header(self, manager, client):
        manager.observe("s1", "ctx-1")
        frozen = manager.credentials().get_frozen_credentials()
        assert frozen.access_key == "ASIADECORATED1"
        assert client.calls == [("issue", "ctx-1")]

    @pytest.mark.skipif(not wic._SUPPORTS_ACCOUNT_ID, reason="botocore without account ID support")
    def test_account_id_comes_from_assumed_role_arn(self, manager):
        manager.observe("s1", "ctx-1")
        assert manager.credentials().get_frozen_credentials().account_id == "111122223333"

    def test_same_session_does_not_reissue(self, manager, client):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        credentials.get_frozen_credentials()
        manager.observe("s1", "ctx-2")
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        assert client.calls == [("issue", "ctx-1")]

    def test_refresh_before_expiry_keeps_latest_refresh_token(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED2"
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED3"
        assert client.calls == [("issue", "ctx-1"), ("refresh", "refresh1"), ("refresh", "refresh2")]

    def test_reissue_after_refresh_token_expiry_uses_latest_header(self, manager, client, clock):
        client.refresh_lifetime = 1800
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        manager.observe("s1", "ctx-latest")
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED2"
        assert client.calls[-1] == ("issue", "ctx-latest")

    def test_reissue_when_refresh_token_rejected(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        manager.observe("s1", "ctx-latest")
        client.errors = [wic._InvalidRequestError("HTTP 400", 400)]
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED2"
        assert client.calls[1:] == [("refresh", "refresh1"), ("issue", "ctx-latest")]

    def test_refresh_token_without_expiration_is_used(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        manager._refresh_token_expiration = None
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        credentials.get_frozen_credentials()
        assert client.calls[-1] == ("refresh", "refresh1")

    def test_response_without_refresh_token_reissues_next_time(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        original_next = client._next

        def no_refresh_token(kind, value):
            issued = original_next(kind, value)
            return wic._IssuedCredentials(**{**issued.__dict__, "refresh_token": None})

        client._next = no_refresh_token
        credentials = manager.credentials()
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        credentials.get_frozen_credentials()
        assert [kind for kind, _ in client.calls] == ["issue", "issue"]


class TestNewSessionSwitching:
    def test_shared_object_switches_on_new_session(self, manager, client):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        manager.observe("s2", "ctx-2")
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED2"
        assert client.calls == [("issue", "ctx-1"), ("issue", "ctx-2")]
        # Settled: no further calls.
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED2"
        assert len(client.calls) == 2

    def test_base_credentials_switch_on_first_header(self, manager, client):
        credentials = manager.credentials()
        assert credentials.get_frozen_credentials().access_key == "AKIABASE"
        manager.observe("s1", "ctx-1")
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"

    def test_startup_client_default_session_and_new_session_all_switch(self, runtime, client):
        wic._install_workload_identity_credentials()
        startup_client = boto3.client("sts", region_name="us-west-2")
        default_session_credentials = boto3._get_default_session().get_credentials()
        startup_credentials = startup_client._request_signer._credentials
        assert startup_credentials.get_frozen_credentials().access_key == "AKIABASE"
        assert default_session_credentials.get_frozen_credentials().access_key == "AKIABASE"

        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        assert startup_credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        assert default_session_credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        assert boto3.Session().get_credentials().get_frozen_credentials().access_key == "ASIADECORATED1"

        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-2", "s2")
        assert startup_credentials.get_frozen_credentials().access_key == "ASIADECORATED2"
        assert default_session_credentials.get_frozen_credentials().access_key == "ASIADECORATED2"
        assert boto3.Session().get_credentials().get_frozen_credentials().access_key == "ASIADECORATED2"
        assert client.calls == [("issue", "ctx-1"), ("issue", "ctx-2")]

    def test_session_arriving_during_fetch_is_caught_up(self, manager, client):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        manager.observe("s2", "ctx-2")
        original_issue = client.issue

        def issue_and_new_session(value):
            issued = original_issue(value)
            if value == "ctx-2":
                manager.observe("s3", "ctx-3")
            return issued

        client.issue = issue_and_new_session
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED3"
        assert [value for _, value in client.calls] == ["ctx-1", "ctx-2", "ctx-3"]


class TestSessionScopedBaseCredentials:
    @pytest.fixture
    def base_provider(self):
        return SessionBaseProvider()

    def test_startup_and_new_clients_switch_to_each_sessions_base_credentials(self, runtime, base_provider, client):
        wic._install_workload_identity_credentials()
        # Resolved before any request, as at process start.
        startup_client = boto3.client("sts", region_name="us-west-2")
        startup_credentials = startup_client._request_signer._credentials
        assert startup_credentials.get_frozen_credentials().access_key == "AKIABASE1"

        wic._capture_workload_identity_context(None, "a")
        assert startup_credentials.get_frozen_credentials().access_key == "AKIABASE2"
        assert boto3.client("sts", region_name="us-west-2")._request_signer._credentials.access_key == "AKIABASE2"
        assert boto3.Session().get_credentials().get_frozen_credentials().access_key == "AKIABASE2"

        wic._capture_workload_identity_context(None, "b")
        assert startup_credentials.get_frozen_credentials().access_key == "AKIABASE3"
        assert boto3.Session().get_credentials().get_frozen_credentials().access_key == "AKIABASE3"
        assert base_provider.loads == 3
        assert client.calls == []

    def test_same_session_does_not_read_base_credentials_again(self, manager, base_provider, clock):
        credentials = manager.credentials()
        manager.observe("a")
        assert credentials.get_frozen_credentials().access_key == "AKIABASE2"
        for _ in range(3):
            manager.observe("a")
            assert credentials.get_frozen_credentials().access_key == "AKIABASE2"
        assert base_provider.loads == 2
        # The periodic re-read within the session keeps the same execution role credentials.
        clock.advance(wic.BASE_REPORTED_LIFETIME_SECONDS)
        assert credentials.get_frozen_credentials().access_key == "AKIABASE2"
        assert base_provider.loads == 2

    def test_issue_for_new_session_is_signed_with_that_sessions_base_credentials(self, base_provider, clock):
        signed_with = []
        fake = FakeClient(clock)
        signing_client = SimpleNamespace(
            issue=lambda context: signed_with.append(signer().access_key) or fake.issue(context),
            refresh=lambda token: signed_with.append(signer().access_key) or fake.refresh(token),
        )
        manager = wic._WorkloadIdentityCredentialManager(
            client_factory=lambda s: signing_client, base_provider_factory=lambda: base_provider, clock=clock
        )
        signer = manager._signing_credentials
        credentials = manager.credentials()
        assert credentials.get_frozen_credentials().access_key == "AKIABASE1"

        manager.observe("a", "ctx-a")
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        manager.observe("a", "ctx-a")
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED2"

        manager.observe("b", "ctx-b")
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED3"
        assert signed_with == ["AKIABASE2", "AKIABASE2", "AKIABASE3"]
        assert [kind for kind, _ in fake.calls] == ["issue", "refresh", "issue"]
        assert base_provider.loads == 3

    def test_unavailable_decoration_reads_base_credentials_per_session(self, manager, client, base_provider):
        manager.observe("a", "ctx-a")
        client.errors = [wic._UnknownOperationError("HTTP 400 (UnknownOperationException)", 400)]
        credentials = manager.credentials()
        assert manager.unavailable
        assert credentials.get_frozen_credentials().access_key == "AKIABASE1"
        manager.observe("b", "ctx-b")
        assert credentials.get_frozen_credentials().access_key == "AKIABASE2"
        assert len(client.calls) == 1


# ---------------------------------------------------------------------------
# Errors and failing closed
# ---------------------------------------------------------------------------


class TestErrorsAndFailClosed:
    def test_access_denied_raises(self, manager, client):
        manager.observe("s1", "ctx-1")
        client.errors = [wic._AccessDeniedError("GetIAMWorkloadIdentityCredentials failed: HTTP 403", 403)]
        with pytest.raises(CredentialRetrievalError) as excinfo:
            manager.credentials()
        assert "HTTP 403" in str(excinfo.value)
        assert "ctx-1" not in str(excinfo.value)

    def test_invalid_context_on_issue_raises(self, manager, client):
        manager.observe("s1", "ctx-1")
        client.errors = [wic._InvalidRequestError("HTTP 400", 400)]
        with pytest.raises(CredentialRetrievalError):
            manager.credentials()

    def test_new_session_failure_does_not_fall_back(self, manager, client):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        credentials.get_frozen_credentials()
        manager.observe("s2", "ctx-2")
        client.errors = [wic._AccessDeniedError("HTTP 403", 403)]
        with pytest.raises(CredentialRetrievalError):
            credentials.get_frozen_credentials()
        # The next use tries again and recovers.
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED2"

    def test_header_seen_without_base_credentials_raises(self, clock):
        signing_client = SimpleNamespace(issue=lambda context: signer())
        manager = wic._WorkloadIdentityCredentialManager(
            client_factory=lambda s: signing_client, base_provider_factory=lambda: FakeBaseProvider(None), clock=clock
        )
        signer = manager._signing_credentials
        manager.observe("s1", "ctx-1")
        with pytest.raises(CredentialRetrievalError) as excinfo:
            manager.credentials()
        assert "Execution role credentials are not available" in str(excinfo.value)

    def test_unexpected_error_is_wrapped(self, manager, client):
        manager.observe("s1", "ctx-1")
        client.errors = [ValueError("bad")]
        with pytest.raises(CredentialRetrievalError):
            manager.credentials()

    def test_advisory_refresh_failure_keeps_decorated_credentials(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        client.errors = [wic._RetryableError("HTTP 503", 503)]
        clock.advance(3600 - wic.ADVISORY_REFRESH_SECONDS + 1)
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"

    def test_mandatory_refresh_failure_raises(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        client.errors = [wic._RetryableError("HTTP 503", 503)]
        clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
        with pytest.raises(CredentialRetrievalError):
            credentials.get_frozen_credentials()

    def test_refresh_without_any_credentials_raises(self, manager, base_provider):
        base_provider.credentials = None
        with pytest.raises(CredentialRetrievalError):
            manager._refresh_metadata()

    def test_frozen_credentials_without_any_credentials_raises(self, manager, base_provider):
        base_provider.credentials = None
        with pytest.raises(CredentialRetrievalError):
            manager.frozen_credentials()

    def test_missing_context_raises(self, manager):
        with pytest.raises(CredentialRetrievalError):
            manager._obtain(None, True)

    def test_unknown_operation_falls_back_to_base_credentials(self, manager, client, caplog):
        manager.observe("s1", "ctx-1")
        client.errors = [wic._UnknownOperationError("HTTP 400 (UnknownOperationException)", 400)]
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            credentials = manager.credentials()
        assert manager.unavailable
        assert credentials.get_frozen_credentials().access_key == "AKIABASE"
        manager.observe("s2", "ctx-2")
        assert credentials.get_frozen_credentials().access_key == "AKIABASE"
        assert len(client.calls) == 1
        assert any("not available" in r.getMessage() for r in caplog.records)

    def test_no_secrets_in_logs(self, manager, client, clock, caplog):
        with caplog.at_level(logging.DEBUG):
            manager.observe("s1", "ctx-secret-value")
            credentials = manager.credentials()
            clock.advance(3600 - wic.MANDATORY_REFRESH_SECONDS + 1)
            credentials.get_frozen_credentials()
        text = caplog.text
        for secret in ("ctx-secret-value", "secret1", "token1", "refresh1", "secret2", "token2"):
            assert secret not in text

    def test_issued_credentials_repr_hides_secrets(self, client):
        issued = client.issue("ctx")
        assert "secret" not in repr(issued)
        assert "token" not in repr(issued).replace("_IssuedCredentials", "")


# ---------------------------------------------------------------------------
# Single flight
# ---------------------------------------------------------------------------


class TestSingleFlight:
    def test_concurrent_first_use_fetches_once(self, manager, client):
        client.delay = 0.1
        manager.observe("s1", "ctx-1")
        results = []
        barrier = threading.Barrier(10)

        def use():
            barrier.wait()
            results.append(manager.frozen_credentials()[0].access_key)

        threads = [threading.Thread(target=use) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results == ["ASIADECORATED1"] * 10
        assert client.calls == [("issue", "ctx-1")]

    def test_concurrent_switch_fetches_once(self, manager, client):
        manager.observe("s1", "ctx-1")
        credentials = manager.credentials()
        client.delay = 0.1
        manager.observe("s2", "ctx-2")
        results = []
        barrier = threading.Barrier(10)

        def use():
            barrier.wait()
            results.append(credentials.get_frozen_credentials().access_key)

        threads = [threading.Thread(target=use) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results == ["ASIADECORATED2"] * 10
        assert client.calls == [("issue", "ctx-1"), ("issue", "ctx-2")]

    def test_frozen_credentials_reports_expiry(self, manager, clock):
        manager.observe("s1", "ctx-1")
        frozen, expiry = manager.frozen_credentials()
        assert frozen.access_key == "ASIADECORATED1"
        assert expiry == clock() + datetime.timedelta(seconds=3600)

    def test_expiry_cache_is_bounded(self, manager):
        for n in range(10):
            manager._metadata(f"AKID{n}", "s", "t", T0)
        assert len(manager._expiry_by_access_key) == 4


# ---------------------------------------------------------------------------
# Data plane client
# ---------------------------------------------------------------------------


class FakeHttp:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def send(self, request):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        status, headers, data = response
        return SimpleNamespace(status_code=status, headers=headers, content=data)


def _ok(expiration=1767229200, refresh_expiration="2026-01-01T09:00:00Z"):
    return (
        200,
        {},
        json.dumps(
            {
                "credentials": {
                    "accessKeyId": "ASIAOK",
                    "secretAccessKey": "secret",
                    "sessionToken": "token",
                    "expiration": expiration,
                },
                "assumedRoleArn": ROLE_ARN,
                "refreshToken": "refresh-token",
                "refreshTokenExpiration": refresh_expiration,
            }
        ).encode(),
    )


def _client(responses, **kwargs):
    http = FakeHttp(responses)
    sleeps = []
    c = wic._WorkloadIdentityCredentialsClient(
        "us-west-2",
        lambda: BASE.get_frozen_credentials(),
        endpoint_url=kwargs.pop("endpoint_url", "https://dp.example.amazonaws.com"),
        http_session=http,
        sleep=sleeps.append,
        **kwargs,
    )
    return c, http, sleeps


class TestDataPlaneClient:
    def test_issue_request_is_signed_json(self):
        c, http, _ = _client([_ok()])
        issued = c.issue("ctx-1")
        request = http.requests[0]
        assert request.method == "POST"
        assert request.url == "https://dp.example.amazonaws.com/identities/GetIAMWorkloadIdentityCredentials"
        assert json.loads(request.body) == {"mode": {"issue": {"encryptedContext": "ctx-1"}}}
        assert request.headers["Content-Type"] == "application/json"
        authorization = request.headers["Authorization"]
        assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIABASE/")
        assert "/us-west-2/bedrock-agentcore/aws4_request" in authorization
        assert request.headers["X-Amz-Security-Token"] == "basetoken"
        assert issued.access_key == "ASIAOK"
        assert issued.expiration == datetime.datetime(2026, 1, 1, 1, tzinfo=datetime.timezone.utc)
        assert issued.refresh_token == "refresh-token"
        assert issued.refresh_token_expiration == datetime.datetime(2026, 1, 1, 9, tzinfo=datetime.timezone.utc)

    def test_refresh_request_body(self):
        c, http, _ = _client([_ok(expiration="2026-01-01T01:00:00Z", refresh_expiration=None)])
        issued = c.refresh("refresh-token")
        assert json.loads(http.requests[0].body) == {"mode": {"refresh": {"refreshToken": "refresh-token"}}}
        assert issued.refresh_token_expiration is None
        assert issued.expiration == datetime.datetime(2026, 1, 1, 1, tzinfo=datetime.timezone.utc)

    def test_naive_timestamp_is_utc(self):
        assert wic._parse_time("2026-01-01T01:00:00").tzinfo is not None

    def test_default_endpoint_for_region(self):
        c = wic._WorkloadIdentityCredentialsClient("eu-west-1", lambda: BASE.get_frozen_credentials())
        assert (
            c._url == "https://bedrock-agentcore.eu-west-1.amazonaws.com/identities/GetIAMWorkloadIdentityCredentials"
        )

    def test_endpoint_override(self):
        with patch("bedrock_agentcore._utils.endpoints.DP_ENDPOINT_OVERRIDE", "https://override.amazonaws.com"):
            c = wic._WorkloadIdentityCredentialsClient("us-west-2", lambda: BASE.get_frozen_credentials())
        assert c._url.startswith("https://override.amazonaws.com/identities/")

    def test_invalid_region_rejected(self):
        with pytest.raises(ValueError):
            wic._WorkloadIdentityCredentialsClient("bad region", lambda: BASE.get_frozen_credentials())

    @pytest.mark.parametrize(
        "response,error",
        [
            ((400, {}, b'{"message":"expired"}'), wic._InvalidRequestError),
            ((403, {}, b'{"__type":"AccessDeniedException"}'), wic._AccessDeniedError),
            ((404, {}, b""), wic.WorkloadIdentityCredentialsError),
            ((400, {"x-amzn-ErrorType": "UnknownOperationException:http://x/"}, b"{}"), wic._UnknownOperationError),
            ((404, {}, b'{"__type":"example.service#UnknownOperationException"}'), wic._UnknownOperationError),
            ((200, {}, b"not json"), wic.WorkloadIdentityCredentialsError),
            ((200, {}, b'{"credentials":{}}'), wic.WorkloadIdentityCredentialsError),
        ],
    )
    def test_error_mapping(self, response, error):
        c, _, sleeps = _client([response])
        with pytest.raises(error) as excinfo:
            c.issue("ctx-secret")
        assert "ctx-secret" not in str(excinfo.value)
        assert sleeps == []

    def test_error_code_from_body_code(self):
        assert wic._error_code({}, {"code": "Thing"}) == "Thing"
        assert wic._error_code({}, {"__type": 5}) is None
        assert wic._error_code({}, None) is None

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_retries_throttling_and_server_errors(self, status):
        c, http, sleeps = _client([(status, {}, b"{}"), (status, {}, b"{}"), _ok()])
        assert c.issue("ctx").access_key == "ASIAOK"
        assert len(http.requests) == 3
        assert len(sleeps) == 2
        assert sleeps[0] <= sleeps[1] * 2

    @pytest.mark.parametrize(
        "error",
        [
            EndpointConnectionError(endpoint_url="https://dp.example.amazonaws.com"),
            ProxyConnectionError(proxy_url="http://proxy.example.com:3128", error="refused"),
            ConnectTimeoutError(endpoint_url="https://dp.example.amazonaws.com"),
        ],
    )
    def test_retries_connection_errors(self, error):
        c, http, sleeps = _client([error, _ok()])
        assert c.issue("ctx").access_key == "ASIAOK"
        assert len(sleeps) == 1

    def test_default_http_session_uses_timeouts_and_environment_proxies(self, monkeypatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.com:3128")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        with patch.object(wic, "URLLib3Session") as session_cls:
            wic._WorkloadIdentityCredentialsClient(
                "us-west-2", lambda: BASE.get_frozen_credentials(), endpoint_url="https://dp.example.amazonaws.com"
            )
        kwargs = session_cls.call_args.kwargs
        assert kwargs["proxies"].get("https") == "http://proxy.example.com:3128"
        assert kwargs["timeout"] == (wic._CONNECT_TIMEOUT_SECONDS, wic._READ_TIMEOUT_SECONDS)
        assert kwargs["verify"] is True

    def test_no_proxy_bypasses_proxy(self, monkeypatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.com:3128")
        monkeypatch.setenv("NO_PROXY", "dp.example.amazonaws.com")
        with patch.object(wic, "URLLib3Session") as session_cls:
            wic._WorkloadIdentityCredentialsClient(
                "us-west-2", lambda: BASE.get_frozen_credentials(), endpoint_url="https://dp.example.amazonaws.com"
            )
        assert session_cls.call_args.kwargs["proxies"] == {}

    def test_request_goes_through_proxy(self, monkeypatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.com:3128")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        c = wic._WorkloadIdentityCredentialsClient(
            "us-west-2",
            lambda: BASE.get_frozen_credentials(),
            endpoint_url="https://dp.example.amazonaws.com",
            sleep=lambda _: None,
        )
        managers = []

        def get_connection_manager(url, proxy_url=None):
            managers.append(proxy_url)
            raise ProxyConnectionError(proxy_url=proxy_url, error="refused")

        c._http._get_connection_manager = get_connection_manager
        with pytest.raises(wic._RetryableError):
            c.issue("ctx")
        assert managers == ["http://proxy.example.com:3128"] * wic._MAX_ATTEMPTS

    @pytest.mark.parametrize(
        "verify,environ,expected",
        [
            (None, {}, True),
            (None, {"REQUESTS_CA_BUNDLE": "/etc/requests-ca.pem"}, "/etc/requests-ca.pem"),
            ("/etc/aws-ca.pem", {"REQUESTS_CA_BUNDLE": "/etc/requests-ca.pem"}, "/etc/aws-ca.pem"),
            (False, {}, False),
        ],
    )
    def test_verify_value(self, monkeypatch, verify, environ, expected):
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
        for name, value in environ.items():
            monkeypatch.setenv(name, value)
        assert wic._verify_value(verify) == expected

    def test_blank_ca_bundle_is_rejected(self):
        with pytest.raises(wic.WorkloadIdentityCredentialsError):
            wic._verify_value("  ")

    def test_default_client_uses_aws_ca_bundle(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setenv("AWS_CA_BUNDLE", "/etc/aws-ca.pem")
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
        with patch.object(wic, "URLLib3Session") as session_cls:
            wic._WorkloadIdentityCredentialManager._default_client(lambda: BASE.get_frozen_credentials())
        assert session_cls.call_args.kwargs["verify"] == "/etc/aws-ca.pem"

    def test_gives_up_after_max_attempts(self):
        c, http, sleeps = _client([(500, {}, b"{}")] * wic._MAX_ATTEMPTS)
        with pytest.raises(wic._RetryableError) as excinfo:
            c.issue("ctx")
        assert excinfo.value.status == 500
        assert len(http.requests) == wic._MAX_ATTEMPTS
        assert all(delay <= wic._MAX_RETRY_DELAY_SECONDS for delay in sleeps)

    def test_default_client_uses_region(self, monkeypatch):
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        c = wic._WorkloadIdentityCredentialManager._default_client(lambda: BASE.get_frozen_credentials())
        assert "us-east-1" in c._url

    def test_default_client_without_region_raises(self, monkeypatch, tmp_path):
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
        with pytest.raises(CredentialRetrievalError):
            wic._WorkloadIdentityCredentialManager._default_client(lambda: BASE.get_frozen_credentials())

    def test_default_base_provider_is_instance_metadata(self):
        assert wic._default_base_provider().METHOD == "iam-role"

    def test_default_base_provider_bypasses_wrapper(self, runtime):
        wic._install_workload_identity_credentials()
        wrapped = botocore.credentials.create_credential_resolver
        assert wic._original_credential_resolver_factory() is wrapped.__wrapped__

    def test_account_id_from_arn(self):
        assert wic._account_id_from_arn(ROLE_ARN) == "111122223333"
        assert wic._account_id_from_arn(None) is None
        assert wic._account_id_from_arn("not-an-arn") is None

    def test_parse_time_rejects_other_types(self):
        with pytest.raises(ValueError):
            wic._parse_time(None)

    def test_parse_version(self):
        assert wic._parse_version("1.43.127") == (1, 43, 127)
        assert wic._parse_version("x.y") is None


# ---------------------------------------------------------------------------
# Request context and exchange before the handler
# ---------------------------------------------------------------------------


class TestRequestContextStorage:
    def test_getter_defaults_to_none(self):
        assert contextvars.Context().run(BedrockAgentCoreContext._get_workload_identity_context) is None

    def test_setter_and_getter_are_scoped_to_the_context(self):
        def _set_and_get(value):
            BedrockAgentCoreContext._set_workload_identity_context(value)
            return BedrockAgentCoreContext._get_workload_identity_context()

        assert contextvars.Context().run(_set_and_get, "ctx-1") == "ctx-1"
        assert contextvars.Context().run(_set_and_get, None) is None
        assert contextvars.Context().run(BedrockAgentCoreContext._get_workload_identity_context) is None

    @pytest.mark.parametrize(
        "header_name", [WORKLOAD_IDENTITY_CONTEXT_HEADER, WORKLOAD_IDENTITY_CONTEXT_HEADER.lower()]
    )
    def test_read_header_is_case_insensitive(self, header_name):
        assert wic._read_workload_identity_context({header_name: "ctx-1"}) == "ctx-1"

    def test_read_missing_or_empty_header(self):
        assert wic._read_workload_identity_context({}) is None
        assert wic._read_workload_identity_context({WORKLOAD_IDENTITY_CONTEXT_HEADER: ""}) is None

    def test_build_request_context_stores_header(self):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/invocations",
            "headers": [(WORKLOAD_IDENTITY_CONTEXT_HEADER.lower().encode(), b"ctx-1")],
            "query_string": b"",
        }

        def _build():
            BedrockAgentCoreApp()._build_request_context(Request(scope))
            return BedrockAgentCoreContext._get_workload_identity_context()

        assert contextvars.Context().run(_build) == "ctx-1"

    def test_build_request_context_without_header_clears_value(self):
        scope = {"type": "http", "method": "POST", "path": "/invocations", "headers": [], "query_string": b""}

        def _build():
            BedrockAgentCoreContext._set_workload_identity_context("stale")
            BedrockAgentCoreApp()._build_request_context(Request(scope))
            return BedrockAgentCoreContext._get_workload_identity_context()

        assert contextvars.Context().run(_build) is None


class TestExchangeBeforeHandler:
    @pytest.fixture
    def app_client(self, runtime, client):
        """App whose handlers record the data plane calls made before they run."""
        app = BedrockAgentCoreApp()
        seen = []

        @app.entrypoint
        def handler(payload):
            seen.append(list(client.calls))
            return {"ok": True}

        with patch.object(runtime.endpoint, "start", return_value=True):
            yield SimpleNamespace(app=app, http=TestClient(app), seen=seen)

    @staticmethod
    def _invoke(app_client, session_id="s1", encrypted_context="ctx-1"):
        headers = {SESSION_HEADER: session_id}
        if encrypted_context:
            headers[WORKLOAD_IDENTITY_CONTEXT_HEADER] = encrypted_context
        response = app_client.http.post("/invocations", json={}, headers=headers)
        assert response.status_code == 200

    def test_sync_handler_runs_after_issue(self, app_client):
        self._invoke(app_client)
        assert app_client.seen == [[("issue", "ctx-1")]]

    def test_async_handler_runs_after_issue(self, runtime, client):
        app = BedrockAgentCoreApp()
        seen = []

        @app.entrypoint
        async def handler(payload):
            seen.append(list(client.calls))
            return {"ok": True}

        with patch.object(runtime.endpoint, "start", return_value=True):
            response = TestClient(app).post(
                "/invocations", json={}, headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
            )
        assert response.status_code == 200
        assert seen == [[("issue", "ctx-1")]]

    def test_websocket_handler_runs_after_issue(self, runtime, client):
        app = BedrockAgentCoreApp()
        seen = []

        @app.websocket
        async def handler(websocket, context):
            seen.append(list(client.calls))
            await websocket.accept()
            await websocket.close()

        with patch.object(runtime.endpoint, "start", return_value=True):
            with TestClient(app).websocket_connect(
                "/ws", headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
            ):
                pass
        assert seen == [[("issue", "ctx-1")]]

    def test_handler_aws_calls_use_decorated_credentials(self, runtime, client):
        app = BedrockAgentCoreApp()
        keys = []

        @app.entrypoint
        def handler(payload):
            keys.append(boto3.Session().get_credentials().get_frozen_credentials().access_key)
            return {"ok": True}

        with patch.object(runtime.endpoint, "start", return_value=True):
            TestClient(app).post(
                "/invocations", json={}, headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
            )
        assert keys == ["ASIADECORATED1"]
        assert client.calls == [("issue", "ctx-1")]

    def test_cached_envelope_is_not_reissued(self, app_client, client):
        self._invoke(app_client)
        with patch.object(wic, "_prepare_workload_identity_credentials") as prepare:
            self._invoke(app_client)
            self._invoke(app_client)
        prepare.assert_not_called()
        assert client.calls == [("issue", "ctx-1")]

    def test_new_session_issues_before_handler(self, app_client):
        self._invoke(app_client, "s1", "ctx-1")
        self._invoke(app_client, "s2", "ctx-2")
        assert app_client.seen[-1] == [("issue", "ctx-1"), ("issue", "ctx-2")]

    def test_refresh_before_handler_when_due(self, app_client, client, clock):
        self._invoke(app_client)
        clock.advance(3600 - wic.ADVISORY_REFRESH_SECONDS + 1)
        self._invoke(app_client)
        assert app_client.seen[-1] == [("issue", "ctx-1"), ("refresh", "refresh1")]

    def test_without_header_no_exchange(self, app_client, client):
        self._invoke(app_client, encrypted_context=None)
        assert app_client.seen == [[]]
        assert client.calls == []

    def test_outside_runtime_no_exchange(self, app_client, client, monkeypatch):
        monkeypatch.delenv("AWS_EXECUTION_ENV")
        self._invoke(app_client)
        assert client.calls == []

    def test_failure_fails_request_without_running_handler(self, runtime, client, caplog):
        client.errors = [wic._AccessDeniedError("HTTP 403", 403)]
        app = BedrockAgentCoreApp()
        calls = []

        @app.entrypoint
        def handler(payload):
            calls.append(payload)
            return {"key": boto3.Session().get_credentials().get_frozen_credentials().access_key}

        http = TestClient(app)
        headers = {SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-secret"}
        with patch.object(runtime.endpoint, "start", return_value=True):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                response = http.post("/invocations", json={}, headers=headers)
            assert response.status_code == 500
            assert calls == []
            assert any("Could not obtain" in r.getMessage() for r in caplog.records)
            assert "ctx-secret" not in caplog.text
            assert "ctx-secret" not in response.text
            # The next request tries again.
            response = http.post("/invocations", json={}, headers=headers)
        assert response.status_code == 200
        assert response.json() == {"key": "ASIADECORATED1"}

    def test_websocket_failure_closes_without_running_handler(self, runtime, client):
        from starlette.websockets import WebSocketDisconnect

        client.errors = [wic._AccessDeniedError("HTTP 403", 403)]
        app = BedrockAgentCoreApp()
        calls = []

        @app.websocket
        async def handler(websocket, context):
            calls.append(context)
            await websocket.accept()

        with patch.object(runtime.endpoint, "start", return_value=True):
            with pytest.raises(WebSocketDisconnect):
                with TestClient(app).websocket_connect(
                    "/ws", headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
                ) as ws:
                    ws.receive_text()
        assert calls == []

    def test_ag_ui_failure_fails_request(self, runtime, client):
        from bedrock_agentcore.runtime.ag_ui import AGUIApp

        client.errors = [wic._AccessDeniedError("HTTP 403", 403)]
        app = AGUIApp()
        calls = []

        @app.entrypoint
        async def handler(run_input):
            calls.append(run_input)
            if False:
                yield

        with patch.object(runtime.endpoint, "start", return_value=True):
            response = TestClient(app).post(
                "/invocations", json={}, headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
            )
        assert response.status_code == 500
        assert calls == []

    def test_a2a_executor_does_not_run_on_failure(self, runtime, client):
        from bedrock_agentcore.runtime.a2a import _WorkloadIdentityReadyExecutor

        client.errors = [wic._AccessDeniedError("HTTP 403", 403)]
        inner = MagicMock()
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        with pytest.raises(wic.WorkloadIdentityContextError):
            asyncio.run(_WorkloadIdentityReadyExecutor(inner).execute(None, None))
        inner.execute.assert_not_called()

    def test_unavailable_operation_does_not_fail_request(self, runtime, client):
        client.errors = [wic._UnknownOperationError("HTTP 400 (UnknownOperationException)", 400)]
        app = BedrockAgentCoreApp()

        @app.entrypoint
        def handler(payload):
            return {"key": boto3.Session().get_credentials().get_frozen_credentials().access_key}

        with patch.object(runtime.endpoint, "start", return_value=True):
            response = TestClient(app).post(
                "/invocations", json={}, headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
            )
        assert response.status_code == 200
        assert response.json() == {"key": "AKIABASE"}

    def test_exchange_runs_off_the_event_loop_thread(self, runtime, client):
        threads = []
        original_issue = client.issue

        def issue(value):
            threads.append(threading.get_ident())
            return original_issue(value)

        client.issue = issue
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")

        async def _run():
            await wic._aprepare_workload_identity_credentials()
            return threading.get_ident()

        loop_thread = asyncio.run(_run())
        assert len(threads) == 1
        assert threads[0] != loop_thread

    def test_aprepare_skips_thread_when_cached(self, runtime):
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        wic._prepare_workload_identity_credentials()
        with patch.object(wic, "_submit_exchange") as submit:
            asyncio.run(wic._aprepare_workload_identity_credentials())
        submit.assert_not_called()

    def test_needs_exchange(self, manager, clock):
        assert not manager.needs_exchange()
        manager.observe("s1", "ctx-1")
        assert manager.needs_exchange()
        manager.prepare()
        assert not manager.needs_exchange()
        manager.observe("s2", "ctx-2")
        assert manager.needs_exchange()

    def test_prepare_does_not_call_during_unavailable_backoff(self, manager, client):
        manager.observe("s1", "ctx-1")
        client.errors = [wic._UnknownOperationError("HTTP 400 (UnknownOperationException)", 400)]
        manager.prepare()
        assert manager.unavailable
        manager.observe("s2", "ctx-2")
        manager.prepare()
        assert len(client.calls) == 1

    def test_a2a_executor_prepares_before_running(self, runtime, client):
        from bedrock_agentcore.runtime.a2a import _WorkloadIdentityReadyExecutor

        seen = []

        class Inner:
            async def execute(self, context, event_queue):
                seen.append(list(client.calls))

            async def cancel(self, context, event_queue):
                seen.append("cancel")

        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        executor = _WorkloadIdentityReadyExecutor(Inner())
        asyncio.run(executor.execute(None, None))
        asyncio.run(executor.cancel(None, None))
        assert seen == [[("issue", "ctx-1")], "cancel"]

    def test_ag_ui_prepares_before_handler(self, runtime, client):
        from bedrock_agentcore.runtime.ag_ui import AGUIApp

        app = AGUIApp()
        seen = []

        @app.entrypoint
        async def handler(run_input):
            seen.append(list(client.calls))
            if False:
                yield

        body = {
            "threadId": "t",
            "runId": "r",
            "state": {},
            "messages": [],
            "tools": [],
            "context": [],
            "forwardedProps": {},
        }
        with patch.object(runtime.endpoint, "start", return_value=True):
            response = TestClient(app).post(
                "/invocations", json=body, headers={SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-1"}
            )
        assert response.status_code == 200
        assert seen == [[("issue", "ctx-1")]]


# ---------------------------------------------------------------------------
# Import order
# ---------------------------------------------------------------------------


def _default_session_with(method):
    session = _session_with_resolved_credentials(method)
    boto3.DEFAULT_SESSION = session
    return session


class TestDefaultSessionAdoption:
    @staticmethod
    def _warnings(caplog):
        return [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_resolved_execution_role_credentials_are_replaced(self, runtime, client, base_provider, caplog):
        session = _default_session_with("iam-role")
        early_client = boto3.client("sts")
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            wic._install_workload_identity_credentials()
        assert self._warnings(caplog) == []
        assert boto3.DEFAULT_SESSION is session
        assert session.region_name == "eu-west-1"
        shared = session._session.get_credentials()
        assert shared is runtime.manager.credentials()
        # Seeded from the credentials already resolved: nothing is read again, no call is made.
        assert shared.get_frozen_credentials().access_key == "AKIAEARLY"
        assert base_provider.loads == 0
        assert client.calls == []

        later_client = boto3.client("sts")
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        assert later_client._request_signer._credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        # Created before the install: keeps the credentials it resolved.
        assert early_client._request_signer._credentials.get_frozen_credentials().access_key == "AKIAEARLY"

    def test_profile_of_the_session_is_kept(self, runtime, tmp_path, monkeypatch):
        (tmp_path / "config").write_text("[profile agent]\nregion = ap-south-1\n")
        session = boto3.Session(profile_name="agent")
        session._session._credentials = Credentials("AKIAEARLY", "s", "t", method="iam-role")
        monkeypatch.setattr(boto3, "DEFAULT_SESSION", session)
        wic._install_workload_identity_credentials()
        assert session.profile_name == "agent"
        assert session.region_name == "ap-south-1"
        assert session._session.get_credentials().method == wic.PROVIDER_METHOD

    @pytest.mark.parametrize(
        "method", ["env", "shared-credentials-file", "assume-role", "sso", "explicit", "container-role", None]
    )
    def test_application_configured_credentials_are_kept(self, runtime, method, caplog):
        session = _default_session_with(method)
        original = session._session._credentials
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            wic._install_workload_identity_credentials()
        assert session._session._credentials is original
        assert self._warnings(caplog) == []

    def test_explicit_keys_are_kept(self, runtime):
        boto3.setup_default_session(
            aws_access_key_id="AKIAEXPLICIT", aws_secret_access_key="s", region_name="us-west-2"
        )
        boto3.client("sts")
        wic._install_workload_identity_credentials()
        assert boto3.DEFAULT_SESSION._session.get_credentials().access_key == "AKIAEXPLICIT"

    def test_unresolved_default_session_is_left_alone(self, runtime, caplog):
        boto3.setup_default_session(region_name="us-west-2")
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            wic._install_workload_identity_credentials()
        assert boto3.DEFAULT_SESSION._session._credentials is None
        assert self._warnings(caplog) == []
        methods = _methods(boto3.DEFAULT_SESSION._session.get_component("credential_provider"))
        assert wic.PROVIDER_METHOD in methods

    @pytest.mark.parametrize(
        "session",
        [
            object(),  # no _session
            SimpleNamespace(_session=object()),  # no _credentials
            SimpleNamespace(_session=SimpleNamespace(_credentials=SimpleNamespace(method="iam-role"))),  # wrong type
        ],
        ids=["no-botocore-session", "no-credentials-attribute", "unexpected-credentials-type"],
    )
    def test_unexpected_internals_warn_and_leave_session(self, runtime, monkeypatch, caplog, session):
        monkeypatch.setattr(boto3, "DEFAULT_SESSION", session)
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            wic._install_workload_identity_credentials()
        warnings = self._warnings(caplog)
        assert len(warnings) == 1
        assert "Import bedrock_agentcore" in warnings[0].getMessage()
        assert wic._hook_installed.is_set()

    def test_adoption_failure_warns_once_without_secrets(self, runtime, caplog):
        session = _default_session_with("iam-role")
        original = session._session._credentials
        with patch.object(runtime.manager, "adopt_base_credentials", side_effect=RuntimeError("boom")):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                wic._install_workload_identity_credentials()
                wic._install_workload_identity_credentials()
        assert len(self._warnings(caplog)) == 1
        assert "earlysecret" not in caplog.text
        assert session._session._credentials is original

    def test_no_shared_credentials_warns(self, runtime, caplog):
        _default_session_with("iam-role")
        with patch.object(runtime.manager, "adopt_base_credentials", return_value=None):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                wic._install_workload_identity_credentials()
        assert len(self._warnings(caplog)) == 1

    def test_no_default_session_or_boto3(self, runtime, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            wic._adopt_default_session_credentials()
            monkeypatch.delitem(sys.modules, "boto3")
            wic._adopt_default_session_credentials()
        assert self._warnings(caplog) == []

    def test_not_adopted_outside_runtime(self, runtime, monkeypatch):
        monkeypatch.delenv("AWS_EXECUTION_ENV")
        session = _default_session_with("iam-role")
        wic._install_workload_identity_credentials()
        assert session._session._credentials.method == "iam-role"

    def test_adopt_after_a_request_keeps_current_base(self, manager, base_provider):
        manager.observe("s1")
        shared = manager.adopt_base_credentials(Credentials("AKIAEARLY", "s", "t", method="iam-role"))
        assert shared.get_frozen_credentials().access_key == "AKIABASE"


# ---------------------------------------------------------------------------
# Operation not supported: fallback and backoff
# ---------------------------------------------------------------------------


def _unknown_operation():
    return wic._UnknownOperationError("HTTP 400 (UnknownOperationException)", 400)


class TestUnavailableBackoff:
    def test_retries_after_backoff_and_recovers(self, manager, client, clock, caplog):
        manager.observe("s1", "ctx-1")
        client.errors = [_unknown_operation()]
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            credentials = manager.credentials()
            assert credentials.get_frozen_credentials().access_key == "AKIABASE"
            clock.advance(wic._UNAVAILABLE_INITIAL_BACKOFF_SECONDS - 1)
            assert credentials.get_frozen_credentials().access_key == "AKIABASE"
            assert len(client.calls) == 1
            clock.advance(1)
            assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        assert not manager.unavailable
        assert [kind for kind, _ in client.calls] == ["issue", "issue"]
        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(messages) == 2
        assert "not available" in messages[0] and "available again" in messages[1]

    def test_backoff_doubles_up_to_cap_and_warns_on_first_fallback_only(self, manager, client, clock, caplog):
        manager.observe("s1", "ctx-1")
        client.errors = [_unknown_operation() for _ in range(8)]
        backoffs = []
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            credentials = manager.credentials()
            for _ in range(7):
                backoffs.append(manager._unavailable_backoff)
                clock.advance(manager._unavailable_backoff)
                assert credentials.get_frozen_credentials().access_key == "AKIABASE"
        assert backoffs[:4] == [30, 60, 120, 240]
        assert backoffs[4:] == [wic._UNAVAILABLE_MAX_BACKOFF_SECONDS] * 3
        assert len(client.calls) == 8
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings == [
            "Workload identity credentials are not available; using the execution role credentials "
            "and trying again in 30 seconds"
        ]

    def test_later_retries_log_delay_at_debug(self, manager, client, clock, caplog):
        manager.observe("s1", "ctx-1")
        client.errors = [_unknown_operation() for _ in range(3)]
        with caplog.at_level(logging.DEBUG, logger=wic.__name__):
            credentials = manager.credentials()
            for _ in range(2):
                clock.advance(manager._unavailable_backoff)
                credentials.get_frozen_credentials()
        retries = [r for r in caplog.records if "trying again in" in r.getMessage()]
        assert [r.levelno for r in retries] == [logging.WARNING, logging.DEBUG, logging.DEBUG]
        assert retries[1].getMessage().endswith("60 seconds")
        assert retries[2].getMessage().endswith("120 seconds")

    def test_backoff_resets_after_recovery(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        client.errors = [_unknown_operation(), _unknown_operation()]
        credentials = manager.credentials()
        clock.advance(manager._unavailable_backoff)
        credentials.get_frozen_credentials()
        assert manager._unavailable_backoff == 60
        clock.advance(60)
        assert credentials.get_frozen_credentials().access_key == "ASIADECORATED1"
        assert manager._unavailable_backoff == 0
        client.errors = [_unknown_operation()]
        manager.observe("s2", "ctx-2")
        credentials.get_frozen_credentials()
        assert manager._unavailable_backoff == wic._UNAVAILABLE_INITIAL_BACKOFF_SECONDS

    def test_new_session_during_backoff_uses_base_credentials_without_call(self, manager, client):
        manager.observe("s1", "ctx-1")
        client.errors = [_unknown_operation()]
        credentials = manager.credentials()
        manager.observe("s2", "ctx-2")
        assert credentials.get_frozen_credentials().access_key == "AKIABASE"
        assert len(client.calls) == 1

    def test_other_errors_still_fail_closed_after_backoff(self, manager, client, clock):
        manager.observe("s1", "ctx-1")
        client.errors = [_unknown_operation(), wic._AccessDeniedError("HTTP 403", 403)]
        credentials = manager.credentials()
        clock.advance(wic._UNAVAILABLE_INITIAL_BACKOFF_SECONDS + wic.ADVISORY_REFRESH_SECONDS)
        with pytest.raises(CredentialRetrievalError):
            credentials.get_frozen_credentials()


# ---------------------------------------------------------------------------
# Clients created before the hook was installed
# ---------------------------------------------------------------------------


def _session_with_resolved_credentials(method):
    session = boto3.Session(region_name="eu-west-1")
    session._session._credentials = Credentials("AKIAEARLY", "earlysecret", "earlytoken", method=method)
    return session


class TestExistingClientsWarning:
    @staticmethod
    def _warnings(caplog):
        return [r for r in caplog.records if r.levelno == logging.WARNING and "services:" in r.getMessage()]

    def test_warns_once_with_services_of_clients_created_before_install(self, runtime, monkeypatch, caplog):
        session = _session_with_resolved_credentials("iam-role")
        early = [session.client("sts"), session.client("s3", region_name="us-west-2")]
        wic._install_workload_identity_credentials()
        later = boto3.client("sts", region_name="us-west-2")
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            wic._prepare_workload_identity_credentials()
            wic._prepare_workload_identity_credentials()
        warnings = self._warnings(caplog)
        assert len(warnings) == 1
        assert "s3, sts" in warnings[0].getMessage()
        assert "earlysecret" not in caplog.text
        assert early and later

    def test_no_warning_when_clients_use_the_provider_or_their_own_credentials(self, runtime, caplog):
        wic._install_workload_identity_credentials()
        clients = [
            boto3.client("sts", region_name="us-west-2"),
            boto3.client("s3", region_name="us-west-2", aws_access_key_id="AKIAOWN", aws_secret_access_key="own"),
        ]
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            wic._prepare_workload_identity_credentials()
        assert self._warnings(caplog) == []
        assert clients

    def test_no_check_before_any_context(self, runtime):
        wic._install_workload_identity_credentials()
        with patch.object(wic, "_services_of_clients_with_execution_role_credentials") as scan:
            wic._prepare_workload_identity_credentials()
        scan.assert_not_called()
        assert not wic._client_check_done.is_set()

    def test_no_check_without_hook(self, runtime):
        runtime.manager.observe("s1", "ctx-1")
        with patch.object(wic, "_services_of_clients_with_execution_role_credentials") as scan:
            wic._warn_about_clients_with_execution_role_credentials()
        scan.assert_not_called()

    def test_check_never_raises(self, runtime, caplog):
        wic._install_workload_identity_credentials()
        with patch.object(wic.gc, "get_objects", side_effect=RuntimeError("boom")):
            wic._warn_about_clients_with_execution_role_credentials()
        assert wic._client_check_done.is_set()


class TestRequestFailsClosed:
    HEADERS = {SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-secret"}

    @pytest.fixture
    def failing_observe(self, runtime):
        with patch.object(runtime.manager, "observe", side_effect=RuntimeError("boom")):
            yield

    def test_http_invocation_returns_500_without_running_handler(self, failing_observe):
        app = BedrockAgentCoreApp()
        calls = []

        @app.entrypoint
        def handler(payload):
            calls.append(payload)
            return {"ok": True}

        response = TestClient(app).post("/invocations", json={}, headers=self.HEADERS)
        assert response.status_code == 500
        assert "ctx-secret" not in response.text
        assert calls == []

    def test_next_request_is_served(self, runtime, client):
        app = BedrockAgentCoreApp()

        @app.entrypoint
        def handler(payload):
            return {"key": boto3.Session().get_credentials().get_frozen_credentials().access_key}

        http = TestClient(app)
        with patch.object(runtime.endpoint, "start", return_value=True):
            with patch.object(runtime.manager, "observe", side_effect=RuntimeError("boom")):
                assert http.post("/invocations", json={}, headers=self.HEADERS).status_code == 500
            response = http.post("/invocations", json={}, headers=self.HEADERS)
        assert response.status_code == 200
        assert response.json() == {"key": "ASIADECORATED1"}

    def test_websocket_is_closed_without_running_handler(self, failing_observe):
        from starlette.websockets import WebSocketDisconnect

        app = BedrockAgentCoreApp()
        calls = []

        @app.websocket
        async def handler(websocket, context):
            calls.append(context)
            await websocket.accept()

        with pytest.raises(WebSocketDisconnect):
            with TestClient(app).websocket_connect("/ws", headers=self.HEADERS) as ws:
                ws.receive_text()
        assert calls == []

    def test_ag_ui_invocation_returns_500(self, failing_observe):
        from bedrock_agentcore.runtime.ag_ui import AGUIApp

        app = AGUIApp()

        @app.entrypoint
        async def handler(run_input):
            if False:
                yield

        response = TestClient(app).post("/invocations", json={}, headers=self.HEADERS)
        assert response.status_code == 500
        assert "ctx-secret" not in response.text

    def test_ag_ui_websocket_is_closed(self, failing_observe):
        from starlette.websockets import WebSocketDisconnect

        from bedrock_agentcore.runtime.ag_ui import AGUIApp

        app = AGUIApp()

        @app.entrypoint
        async def handler(run_input):
            if False:
                yield

        with pytest.raises(WebSocketDisconnect):
            with TestClient(app).websocket_connect("/ws", headers=self.HEADERS) as ws:
                ws.receive_text()

    def test_a2a_context_builder_raises(self, failing_observe):
        from bedrock_agentcore.runtime.a2a import BedrockCallContextBuilder

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [(k.lower().encode(), v.encode()) for k, v in self.HEADERS.items()],
            "query_string": b"",
        }
        with pytest.raises(wic.WorkloadIdentityContextError):
            contextvars.Context().run(BedrockCallContextBuilder().build, Request(scope))

    def test_without_context_request_is_served(self, failing_observe):
        app = BedrockAgentCoreApp()

        @app.entrypoint
        def handler(payload):
            return {"ok": True}

        response = TestClient(app).post("/invocations", json={}, headers={SESSION_HEADER: "s1"})
        assert response.status_code == 200


class TestUnknownOperationMatching:
    @pytest.mark.parametrize(
        "code",
        [
            "UnknownOperationException",
            "UnknownOperationException:http://internal.example/",
            "example.service#UnknownOperationException",
            "example.service#UnknownOperationException:http://internal.example/",
        ],
    )
    def test_matches_after_normalizing(self, code):
        c, _, _ = _client([(400, {"x-amzn-ErrorType": code}, b"{}")])
        with pytest.raises(wic._UnknownOperationError):
            c.issue("ctx")

    @pytest.mark.parametrize(
        "code",
        ["UnknownOperation", "UnknownOperationExceptionX", "NotUnknownOperationException", "unknownoperationexception"],
    )
    def test_similar_codes_do_not_match(self, code):
        c, _, _ = _client([(400, {"x-amzn-ErrorType": code}, b"{}")])
        with pytest.raises(wic._InvalidRequestError):
            c.issue("ctx")


class TestPrepareBudget:
    def test_read_timeout_fits_the_budget(self):
        assert wic._CONNECT_TIMEOUT_SECONDS == 2.0
        assert wic._READ_TIMEOUT_SECONDS == 5.0
        assert wic._PREPARE_BUDGET_SECONDS == 5.0

    def test_slow_exchange_fails_request_and_later_request_waits_for_it(self, runtime, client, monkeypatch, caplog):
        monkeypatch.setattr(wic, "_PREPARE_BUDGET_SECONDS", 0.05)
        release = threading.Event()
        original_issue = client.issue

        def slow_issue(value):
            assert release.wait(10)
            return original_issue(value)

        client.issue = slow_issue
        app = BedrockAgentCoreApp()
        calls = []

        @app.entrypoint
        def handler(payload):
            calls.append(boto3.Session().get_credentials().get_frozen_credentials().access_key)
            return {"ok": True}

        http = TestClient(app)
        headers = {SESSION_HEADER: "s1", WORKLOAD_IDENTITY_CONTEXT_HEADER: "ctx-secret"}
        with patch.object(runtime.endpoint, "start", return_value=True):
            with caplog.at_level(logging.WARNING, logger=wic.__name__):
                first = http.post("/invocations", json={}, headers=headers)
                second = http.post("/invocations", json={}, headers=headers)
            assert first.status_code == second.status_code == 500
            assert calls == []
            # Both requests share the one exchange still in flight.
            assert wic._exchange_future is not None and not wic._exchange_future.done()
            release.set()
            wic._exchange_future.result(timeout=10)
            assert http.post("/invocations", json={}, headers=headers).status_code == 200
        assert calls == ["ASIADECORATED1"]
        assert client.calls == [("issue", "ctx-secret")]
        assert any("not obtained within" in r.getMessage() for r in caplog.records)
        assert "ctx-secret" not in caplog.text

    def test_timed_out_exchange_failure_is_collected(self, runtime, client, monkeypatch):
        monkeypatch.setattr(wic, "_PREPARE_BUDGET_SECONDS", 0.05)
        release = threading.Event()

        def slow_denied(value):
            assert release.wait(10)
            raise wic._AccessDeniedError("HTTP 403", 403)

        client.issue = slow_denied
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        with pytest.raises(wic.WorkloadIdentityContextError):
            asyncio.run(wic._aprepare_workload_identity_credentials())
        future = wic._exchange_future
        release.set()
        concurrent.futures.wait([future], timeout=10)
        assert isinstance(future.exception(), CredentialRetrievalError)
        # A finished exchange is replaced by a new one on the next request.
        client.issue = FakeClient(client.clock).issue
        asyncio.run(wic._aprepare_workload_identity_credentials())
        assert wic._exchange_future is not future

    def test_exchange_within_budget_has_no_warning(self, runtime, caplog):
        with patch.object(runtime.endpoint, "start", return_value=True):
            wic._capture_workload_identity_context("ctx-1", "s1")
        with caplog.at_level(logging.WARNING, logger=wic.__name__):
            asyncio.run(wic._aprepare_workload_identity_credentials())
        assert not any("not obtained within" in r.getMessage() for r in caplog.records)
        assert not runtime.manager.needs_exchange()


class TestContextIsNotPublic:
    def test_no_public_accessors(self):
        public = [name for name in dir(BedrockAgentCoreContext) if not name.startswith("_")]
        assert not any("identity_context" in name for name in public)

    def test_not_exported(self):
        import bedrock_agentcore
        import bedrock_agentcore.runtime

        for module in (bedrock_agentcore, bedrock_agentcore.runtime):
            assert not any("identity_context" in name.lower() for name in module.__all__)

    def test_not_in_request_context_headers(self):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/invocations",
            "headers": [
                (WORKLOAD_IDENTITY_CONTEXT_HEADER.lower().encode(), b"ctx-1"),
                (b"x-amzn-bedrock-agentcore-runtime-custom-thing", b"v"),
            ],
            "query_string": b"",
        }

        def _build():
            context = BedrockAgentCoreApp()._build_request_context(Request(scope))
            return context.request_headers, BedrockAgentCoreContext.get_request_headers()

        for headers in contextvars.Context().run(_build):
            assert headers
            assert not any(k.lower() == WORKLOAD_IDENTITY_CONTEXT_HEADER.lower() for k in headers)
            assert "ctx-1" not in headers.values()
