# Strands tools for AgentCore

## Browser tools

`BrowserTools` gives a [Strands](https://strandsagents.com) agent 22 tools backed by an
[AgentCore Browser](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-tool.html)
session, driven through Playwright.

### Install

```bash
pip install 'bedrock-agentcore[strands-agents-browser]'
```

Playwright connects to the remote AgentCore browser over CDP, so `playwright install` isn't needed.

### Usage

```python
from strands import Agent
from bedrock_agentcore.tools.integrations.strands import BrowserTools

with BrowserTools(region="us-west-2") as browser:
    agent = Agent(tools=browser.tools)
    agent("Open https://example.com and tell me the title")
    agent("Open https://example.org in a new tab, then list the tabs")
```

Each tool is also an attribute you can call directly: `await browser.navigate(url="https://example.com")`.
`browser.get_client()` returns the `PlaywrightBrowser` driver, whose methods return the payload and
raise instead of returning an error result.

Use one `BrowserTools` per user or conversation: sessions, cookies and logins are shared by everything
that uses the same instance.

### Cleanup

Leaving the `with` block, or calling `close()` (`await aclose()` in async code), closes every browser
and stops every AgentCore session within 10 s. If you forget, the same cleanup runs when the object is
garbage-collected or the interpreter exits, with a warning.

`SIGTERM`, `SIGKILL` and `os._exit()` end the process without that cleanup, so the AgentCore sessions
keep running until their `session_timeout_seconds` (default 3600) runs out. For `SIGTERM`, install a
handler that exits normally, so the `with` block (or the exit-time cleanup) closes the tools:

```python
import signal, sys

signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))
```

Don't call `close()` from a signal handler. The handler runs on the thread it interrupted, which may be
holding the tools' locks, so `close()` can hang. `sys.exit()` unwinds first and releases them.

A second `Ctrl+C` (`SIGINT`) while `close()` is already waiting can interrupt it and leave a session
running until its timeout.

### Sessions and tabs

Every tool except `list_browser_sessions` takes an optional `session_name`. Without it the tool uses
the `default` session, created on the first call. Other sessions are created with
`init_browser_session` (names are 10-36 lowercase letters, digits and hyphens) and ended with
`close_browser_session`. You can also create and stop them from code with `start_session()` /
`stop_session()`.

Calls on one session run one at a time, in the order the agent issued them; calls on different
sessions can run in parallel. Async Strands hooks that suspend (`await` something) before a tool runs
can reorder calls before they reach the tools; if you have such hooks and order matters, use
`SequentialToolExecutor`.

If a session's connection to the browser drops, the call that finds out returns an error and the
session is closed. The next call without `session_name` starts a new default session. Calls on a
named session that was closed or dropped return that error until you create it again with
`init_browser_session`.

The first tab is `main`. `new_tab` opens a tab and makes it active; pages the site opens (pop-ups)
get ids like `tab_3` but don't become active. Page tools act on the active tab; use `list_tabs` and
`switch_tab` to move between tabs. A crashed tab stays listed until you close it with `close_tab`.

### Limits

- `action_timeout_seconds` (default 120, `None` for no limit) limits each browser action. On timeout
  the tools stop the scripts running in every tab of the session and return an error; the tab and
  session stay open. Session tools and `close_tab` aren't limited this way.
- A pop-up whose script is already busy when it opens can't be interrupted, only closed with
  `close_tab`.
- If `navigate`, `refresh` or `back` loads a same-site page in a tab whose script is spinning, the
  browser can stop answering for that tab. Later calls on it time out (each still returns within the
  limit plus 15 s) until you close it with `close_tab`.
- `max_content_chars` (default 20,000, `None` for no limit) truncates text returned by `get_text`,
  `get_html`, `evaluate`, `execute_cdp` and `network_intercept`; results say `truncated: true` and
  the text ends with `... [truncated <n> chars]`.

### Choosing tools

Pass `include=[...]` to expose only some tools, or `exclude=[...]` to hide some, e.g.
`BrowserTools(exclude=["evaluate", "execute_cdp"])` to keep the agent from running arbitrary
JavaScript or CDP commands. You can't pass both.

### Screenshots

`screenshot` writes PNG or JPEG files inside `screenshot_dir` (default `screenshots`, resolved
against the working directory when `BrowserTools` is created) and returns the path, not the image.
Paths must be relative, end in `.png`, `.jpg` or `.jpeg`, and stay inside that directory; symlinks
out of it aren't followed.

### Recording network requests

`network_intercept` records requests passively from browser events. It never blocks, pauses or
changes requests.

1. `network_intercept(action="start", pattern="*/api/*")` starts recording in every tab of the
   session, including tabs opened later. `capture_bodies=True` also records text bodies.
2. Use the page.
3. `action="read"` returns the finished requests and removes them; `action="stop"` returns what's left
   and stops recording. Both take an optional `pattern` (default: all patterns).

Patterns match the whole URL, case-sensitively, including the query string: `*` matches anything
(also `/`), `?` one character, and `[abc]` one of the characters. For example:

- `*/api/*` matches API calls on any host
- `*.json*` matches JSON files, with or without a query string
- `https://example.com/*` matches everything on that site

Each entry has the method, URL, resource type, status, content type, tab, start time, duration,
failure, bodies and a `truncated` flag. Headers and WebSocket traffic aren't recorded, and
service-worker requests have `tab_id: null`. URLs and bodies keep 2,000 characters. Text responses
over 1 MiB, compressed responses over 64 KiB on the wire, responses of unknown size (e.g. from the
cache, without `Content-Length`) and binary bodies are summarised as `<text, N bytes>`,
`<text, compressed N bytes>`, `<text, size unknown>` and `<binary, N bytes>`. At most 200 entries
are kept per pattern (older ones count in `dropped`), and up to 10 patterns can be active.
