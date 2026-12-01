"""Tests for the loopback credentials endpoint."""

import datetime
import json
import logging
import os
import stat
import urllib.error
import urllib.request
from urllib.parse import urlparse

import botocore.credentials
import pytest
from botocore.credentials import ReadOnlyCredentials

from bedrock_agentcore.runtime.credentials_endpoint import (
    AUTH_TOKEN_ENV,
    AUTH_TOKEN_FILE_ENV,
    FULL_URI_ENV,
    MAX_REPORTED_LIFETIME_SECONDS,
    RELATIVE_URI_ENV,
    CredentialsEndpoint,
    container_credentials_configured,
)

FROZEN = ReadOnlyCredentials("ASIAENDPOINT", "endpointsecret", "endpointtoken", "111122223333")


def _in(seconds):
    return datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)


@pytest.fixture
def clean_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("AWS_CONTAINER_"):
            monkeypatch.delenv(name)
    yield
    for name in (FULL_URI_ENV, AUTH_TOKEN_FILE_ENV):
        os.environ.pop(name, None)


@pytest.fixture
def source():
    state = {"credentials": FROZEN, "expiry": _in(3600), "error": None, "calls": 0}

    def get():
        state["calls"] += 1
        if state["error"]:
            raise state["error"]
        return state["credentials"], state["expiry"]

    get.state = state
    return get


@pytest.fixture
def endpoint(clean_env, source):
    ep = CredentialsEndpoint(source)
    assert ep.start() is True
    yield ep
    ep.stop()


def _get(url, token=None):
    request = urllib.request.Request(url)
    if token is not None:
        request.add_header("Authorization", token)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # nosec - loopback test server
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _token(ep):
    with open(ep.token_file) as f:
        return f.read()


class TestCredentialsEndpoint:
    def test_serves_container_credentials_format(self, endpoint):
        status, body = _get(endpoint.url, _token(endpoint))
        assert status == 200
        assert body["AccessKeyId"] == "ASIAENDPOINT"
        assert body["SecretAccessKey"] == "endpointsecret"
        assert body["Token"] == "endpointtoken"
        assert body["AccountId"] == "111122223333"
        assert body["Expiration"].endswith("Z")

    def test_expiration_is_capped(self, endpoint, source):
        _, body = _get(endpoint.url, _token(endpoint))
        expiration = datetime.datetime.strptime(body["Expiration"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc
        )
        assert expiration <= _in(MAX_REPORTED_LIFETIME_SECONDS + 1)

    def test_short_expiry_passes_through(self, endpoint, source):
        source.state["expiry"] = _in(60)
        _, body = _get(endpoint.url, _token(endpoint))
        expiration = datetime.datetime.strptime(body["Expiration"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc
        )
        assert expiration <= _in(61)

    def test_unknown_expiry_uses_cap(self, endpoint, source):
        source.state["expiry"] = None
        source.state["credentials"] = ReadOnlyCredentials("ASIAENDPOINT", "s", "t", None)
        status, body = _get(endpoint.url, _token(endpoint))
        assert status == 200
        assert "AccountId" not in body

    def test_requires_token(self, endpoint, source):
        assert _get(endpoint.url)[0] == 401
        assert _get(endpoint.url, "wrong")[0] == 401
        assert source.state["calls"] == 0

    def test_unknown_path(self, endpoint):
        parsed = urlparse(endpoint.url)
        assert _get(f"{parsed.scheme}://{parsed.netloc}/other", _token(endpoint))[0] == 404

    def test_error_is_503_without_details(self, endpoint, source, caplog):
        source.state["error"] = RuntimeError("secret detail")
        with caplog.at_level(logging.WARNING):
            status, body = _get(endpoint.url, _token(endpoint))
        assert status == 503
        assert "secret detail" not in json.dumps(body)
        assert "secret detail" not in caplog.text

    def test_loopback_only(self, endpoint):
        assert urlparse(endpoint.url).hostname == "127.0.0.1"
        assert endpoint._server.server_address[0] == "127.0.0.1"

    def test_token_file_is_private(self, endpoint):
        assert stat.S_IMODE(os.stat(endpoint.token_file).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(os.path.dirname(endpoint.token_file)).st_mode) == 0o700
        assert len(_token(endpoint)) == 64
        assert "\n" not in _token(endpoint)

    def test_sets_and_clears_environment(self, endpoint):
        assert os.environ[FULL_URI_ENV] == endpoint.url
        assert os.environ[AUTH_TOKEN_FILE_ENV] == endpoint.token_file
        assert AUTH_TOKEN_ENV not in os.environ
        assert endpoint.owns_container_environment()
        token_dir = os.path.dirname(endpoint.token_file)
        endpoint.stop()
        assert FULL_URI_ENV not in os.environ
        assert AUTH_TOKEN_FILE_ENV not in os.environ
        assert not os.path.exists(token_dir)
        assert not endpoint.running
        endpoint.stop()

    def test_start_is_idempotent(self, endpoint):
        url = endpoint.url
        assert endpoint.start() is True
        assert endpoint.url == url

    def test_failed_start_removes_token(self, clean_env, source, monkeypatch, tmp_path):
        import bedrock_agentcore.runtime.credentials_endpoint as module

        monkeypatch.setattr(module.tempfile, "tempdir", str(tmp_path))

        def fail_to_bind(*args):
            raise OSError("bind")

        monkeypatch.setattr(module, "ThreadingHTTPServer", fail_to_bind)
        ep = CredentialsEndpoint(source)
        with pytest.raises(OSError):
            ep.start()
        assert list(tmp_path.iterdir()) == []
        assert not ep.running
        assert FULL_URI_ENV not in os.environ

    def test_failed_thread_start_closes_server(self, clean_env, source, monkeypatch, tmp_path):
        import bedrock_agentcore.runtime.credentials_endpoint as module

        monkeypatch.setattr(module.tempfile, "tempdir", str(tmp_path))
        servers = []
        real_server = module.ThreadingHTTPServer

        def record_server(*args):
            server = real_server(*args)
            servers.append(server)
            return server

        def fail_to_start(self):
            raise RuntimeError("thread")

        monkeypatch.setattr(module, "ThreadingHTTPServer", record_server)
        monkeypatch.setattr(module.threading.Thread, "start", fail_to_start)
        ep = CredentialsEndpoint(source)
        with pytest.raises(RuntimeError):
            ep.start()
        assert len(servers) == 1
        assert servers[0].socket.fileno() == -1
        assert list(tmp_path.iterdir()) == []
        assert not ep.running
        assert FULL_URI_ENV not in os.environ

    def test_new_token_per_start(self, clean_env, source):
        first = CredentialsEndpoint(source)
        second = CredentialsEndpoint(source)
        first.start()
        token = _token(first)
        first.stop()
        second.start()
        try:
            assert _token(second) != token
        finally:
            second.stop()

    @pytest.mark.parametrize("name", [FULL_URI_ENV, RELATIVE_URI_ENV, AUTH_TOKEN_ENV, AUTH_TOKEN_FILE_ENV])
    def test_skipped_when_customer_configured_container_credentials(self, clean_env, source, monkeypatch, name):
        monkeypatch.setenv(name, "customer-value")
        ep = CredentialsEndpoint(source)
        assert ep.start() is False
        assert not ep.running
        assert os.environ[name] == "customer-value"
        assert not ep.owns_container_environment()

    def test_container_credentials_configured(self):
        assert container_credentials_configured({}) is False
        assert container_credentials_configured({"AWS_CONTAINER_CREDENTIALS_FULL_URI": "x"}) is True

    def test_botocore_container_provider_reads_it(self, endpoint):
        credentials = botocore.credentials.ContainerProvider().load()
        assert credentials.get_frozen_credentials().access_key == "ASIAENDPOINT"
