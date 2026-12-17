"""Cleanup and imports in fresh interpreters (§4.5, §4.7)."""

import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[5]

SCRIPT = """
import asyncio, os, sys, threading
from pathlib import Path
from tests.bedrock_agentcore.tools.integrations._harness import FakeEnv
from bedrock_agentcore.tools.integrations.playwright import browser as module

marker, phase = Path(sys.argv[1]), sys.argv[2]
env = FakeEnv()
module.BrowserClient = env.client_factory
module.start_playwright = env.start_playwright
env.stop_hook = lambda client: marker.write_text("stopped")

def ready():
    (marker.parent / "ready").write_text("1")

if phase == "start":
    def start(client):
        ready()
        threading.Event().wait(0.3)
    env.start_hook = start
elif phase == "connect":
    async def connect():
        ready()
        await asyncio.Event().wait()
    env.connect_hook = connect

driver = module.PlaywrightBrowser("us-west-2")
asyncio.run(driver.list_tabs())
"""


def _run(tmp_path: Path, phase: str, interrupt: bool) -> str:
    marker = tmp_path / "marker"
    proc = subprocess.Popen(
        [sys.executable, "-c", SCRIPT, str(marker), phase],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if interrupt:
        for _ in range(500):
            if (tmp_path / "ready").exists():
                break
            time.sleep(0.02)
        proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=30)
    assert marker.exists(), out
    return out


@pytest.mark.parametrize("phase", ["start", "connect"])
def test_sigint_during_creation_stops_the_session(tmp_path, phase):
    _run(tmp_path, phase, interrupt=True)


def test_exit_without_close_stops_the_session(tmp_path):
    out = _run(tmp_path, "exit", interrupt=False)
    assert out.count("PlaywrightBrowser was not closed") == 1


BLOCK = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {blocked!r}:
            raise ImportError("blocked " + name)
sys.meta_path.insert(0, Block())
"""


def _python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, capture_output=True, text=True, timeout=60
    )


def test_imports_without_strands():
    result = _python(
        BLOCK.format(blocked={"strands"})
        + """
import bedrock_agentcore, bedrock_agentcore.tools
import bedrock_agentcore.tools.integrations.playwright
assert "playwright" not in sys.modules, "playwright imported early"
try:
    import bedrock_agentcore.tools.integrations.strands
except ImportError as e:
    print(e)
import bedrock_agentcore.tools.integrations.playwright
"""
    )
    assert result.returncode == 0, result.stderr
    assert "pip install 'bedrock-agentcore[strands-agents-browser]'" in result.stdout


def test_imports_without_playwright():
    result = _python(
        BLOCK.format(blocked={"playwright"})
        + """
import importlib.util
import bedrock_agentcore, bedrock_agentcore.tools
assert "strands" not in sys.modules, "strands imported by the core packages"
from bedrock_agentcore.tools.integrations.playwright import PlaywrightBrowser
from bedrock_agentcore.tools.integrations.strands import BrowserTools
importlib.util.find_spec = lambda name, *a: None
for cls in (PlaywrightBrowser, BrowserTools):
    try:
        cls("us-west-2")
    except ImportError as e:
        print(e)
"""
    )
    assert result.returncode == 0, result.stderr
    message = "playwright is not installed. Run: pip install 'bedrock-agentcore[strands-agents-browser]'"
    assert result.stdout.splitlines() == [message, message]
