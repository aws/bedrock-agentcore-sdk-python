# Spec: Strands browser tools for AgentCore Browser (Python SDK)

Status: ready for implementation. MUST / SHOULD / MAY as in RFC 2119; plain statements in §2–§8 are
requirements too. Notes marked *Why* explain a rule and aren't requirements. Where this spec is
silent, follow `AGENTS.md`, `CONTRIBUTING.md` and `TESTING.md`.

## 1. Scope

Add `BrowserTools` to `bedrock-agentcore`: 22 Strands tools, one per browser action, backed by an
AgentCore Browser session driven through Playwright over CDP.

Reference: the `browser` tool in `strands-agents-tools` v0.8.12
(`src/strands_tools/browser/{browser.py,models.py}`; fetch with
`gh api "repos/strands-agents/tools/contents/<path>?ref=v0.8.12" --jq .content | base64 -d`). Use it
for action semantics and docstrings. Its `init_session`, `list_local_sessions` and `close` map to
`init_browser_session`, `list_browser_sessions` and `close_browser_session` (one session, not all).
Where it differs from this spec, this spec wins.

Out of scope: changes to `BrowserClient`; depending on `strands-agents-tools`; the reference's
`browser_input` shape; TypeScript.

## 2. Public API

```python
from bedrock_agentcore.tools.integrations.strands import BrowserTools
from bedrock_agentcore.tools.integrations.playwright import PlaywrightBrowser

class BrowserTools:
    def __init__(
        self,
        region: str | None = None,
        *,
        identifier: str = "aws.browser.v1",
        session_timeout_seconds: int = 3600,
        start_options: dict[str, Any] | None = None,
        max_content_chars: int | None = 20_000,         # None = no truncation
        screenshot_dir: str | os.PathLike = "screenshots",
        action_timeout_seconds: float | None = 120,     # None = no limit
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
    ) -> None: ...
    tools: list[AgentTool]       # the 22 tools in §5 order, after include / exclude
    # each tool is also an attribute (browser.navigate), even when excluded
    async def start_session(self, session_name: str | None = None, description: str = "Default session") -> None: ...
    async def stop_session(self, session_name: str | None = None) -> None: ...
    def get_client(self) -> PlaywrightBrowser: ...
    def close(self) -> None: ...
    async def aclose(self) -> None: ...   # sync and async context managers call these
```

Constructor (all errors raised here, never at the first tool call):
- `region=None` → `boto3.Session().region_name`; still `None` → `ValueError`.
- `start_options` keys: `viewport`, `proxy_configuration`, `extensions`, `profile_configuration`,
  `enterprise_policies`, `certificates` (forwarded to `BrowserClient.start`). Others → `ValueError`.
- `session_timeout_seconds` int ≥ 1; `max_content_chars` `None` or int ≥ 1;
  `action_timeout_seconds` `None` or > 0; otherwise `ValueError`.
- `include` / `exclude`: unknown names, or both given → `ValueError`.
- `screenshot_dir` is resolved to an absolute path now.
- Playwright not installed (`importlib.util.find_spec("playwright") is None`) → `ImportError` with
  `pip install 'bedrock-agentcore[strands-agents-browser]'`.

`start_session(None)` creates the default session; a name follows §4.2. An existing name →
`ValueError`. `stop_session` behaves as `close_browser_session`. After `close()`, both raise
`RuntimeError("The browser tools have been closed.")`.

`PlaywrightBrowser` is the driver: it owns the loop thread, Playwright, the session registry and
cleanup. Its constructor takes the same keyword arguments as `BrowserTools` except `include` /
`exclude`, validated the same way, and doesn't check for Playwright. It has one async method per
tool, same name and arguments (`session_name` keyword-only), returning the payload dict and raising
`ValueError` (bad arguments) or `RuntimeError` with the §7 message (without `Error: `). It also has
`start_session`, `stop_session`, `close`, `aclose` and context managers. `BrowserTools` creates one,
delegates to it and turns its exceptions into error results (§4.6).

This MUST work as written:

```python
with BrowserTools(region="us-west-2") as browser:
    agent = Agent(tools=browser.tools)
    agent("Open https://example.com and tell me the title")
    agent("Open https://example.org in a new tab, then list the tabs")
```

## 3. Design overview

- **Loop thread.** All Playwright objects live on one event loop on a daemon thread named
  `bedrock-agentcore-browser-loop`, started on first use. Tool calls arrive from other loops
  (Strands runs each sync `agent()` call on a new temporary loop) and are submitted with
  `asyncio.run_coroutine_threadsafe`.
- **Session.** One AgentCore browser session = one `BrowserClient`, one CDP connection, its first
  browser context, its tabs, a *probe session* (`browser.new_browser_cdp_session()`), and network
  recording state. The *registry* maps session names to sessions.
- **Tab.** A Playwright page with an id and an *interrupt session* (`context.new_cdp_session(page)`)
  opened when the tab is registered. *Why:* `Runtime.terminateExecution` reaches a page whose main
  thread is busy only through a CDP session attached before it got busy.
- **Turn.** Each session name has an `asyncio.Lock`. Holding it is the call's *turn*. Every tool
  except `list_browser_sessions` runs inside its turn.
- **One call:** validate → submit to the loop → take the turn → create the session if needed →
  drop check → run the action under the time limit → result.

## 4. Behaviour

### 4.1 Concurrency

- Every tool is an `async def` decorated with `strands.tool`.
- Blocking calls (`BrowserClient`, boto3) run in `asyncio.to_thread`, never on an event loop, except
  `stop()` (§4.5).
- Calls on one session run one at a time, in the order the tool functions started: the tool submits
  to the loop before its first `await`, and the submitted coroutine takes the turn first
  (`asyncio.Lock` wakes waiters in FIFO order). `init_browser_session` takes the turn of the name it
  creates, so `init_browser_session("x")` then `navigate(session_name="x")` in one model response
  works. Calls on one session give the results they would give if run one at a time in that
  order: each call looks up the session when its turn starts, not when it is issued. *Why:* a
  snapshot taken at issue time makes `close(x)`, `init(x)`, `navigate(x)` fail when an earlier
  call is slow. Calls on different sessions MAY run in parallel. The README MUST say that async Strands
  hooks that suspend can reorder calls before they reach the tool, and suggest
  `SequentialToolExecutor` then.
- The registry lock guards only adding and removing entries; it is never held while a session is
  created or closed.
- Concurrent first calls create one default session: the first creates it inside its turn; the
  others wait for the turn. If creation fails, that call returns the error and the next call tries
  again.
- If the caller's await is cancelled, the driver task is cancelled, runs the §4.4 interrupt steps if
  its action had started, and releases the turn.
- MUST NOT use `nest_asyncio`, change the global event loop, or touch private Strands or Playwright
  attributes.

### 4.2 Sessions

- `session_name=None` or `"default"` means the default session, created on first use with
  description `Default session`. Only it is created implicitly.
- `init_browser_session` names match `^[a-z0-9-]{10,36}$`.
- Creating a session, in order:
  1. `BrowserClient(region, integration_source="strands")`, tracked for cleanup (§4.5).
  2. `start(identifier=..., name=<session name>, session_timeout_seconds=..., **start_options)`.
  3. `generate_ws_headers()`, then `chromium.connect_over_cdp(url, headers=headers)`.
  4. Use `contexts[0]` (none → error). Open the probe session (5 s; on failure, the probe opens one
     later).
  5. Register the tab handler (§4.3), then the pages already open; if none, open one. The first page
     is tab `main`. Wait for its interrupt session (5 s).
  6. If any step after `start()` fails: close the browser if connected (5 s), stop the client, return
     the error. Nothing is added to the registry.
- Closing a session: remove it from the registry, close the Playwright browser (5 s), then stop the
  client. Each step is best-effort (on failure or timeout: log a WARNING and continue).
  `close_browser_session` and `stop_session` take the session's turn first, wait for `stop()` at
  most 10 s, and succeed when the session doesn't exist (without creating it).
- **Dropped connection (no reconnect).** At the start of each turn (every tool, including
  `init_browser_session` and `close_browser_session`), and after an action fails or times out, if
  `browser.is_connected()` is false: remove the session from the registry, close it in the
  background (tracked by §4.5), and return the dropped-session error (§7). The session is never
  replaced within the call that found the drop; later calls on `default`, including ones already
  waiting, get a new default session.
- **Ended named sessions.** When a named session is closed or dropped, record why (`closed` /
  `dropped`) on the turn, never from the background close. A call that finds no session under that
  name returns the closed or dropped error (§7) instead of "not found", until a successful
  `init_browser_session` clears the record. The background close removes registry entries only by
  identity, so it never touches a session re-created under the same name.
- **Frozen connection.** A connection can stop answering while `is_connected()` stays true. The
  probe sends `Browser.getVersion` on the probe session, limited to 5 s; failure counts as a drop.
  It runs only as §4.4 step 3 says.
- `close_browser_session` on a dropped session closes it and succeeds. This includes a session
  still registered whose browser is dead: close is exempt from the dropped error and records
  `closed`.

### 4.3 Tabs

- Every page is registered by one plain (not `async`) `context.on("page")` handler, plus the pages
  open at connect. It fires for site pop-ups, CDP-created targets and `context.new_page()` (before
  `new_page()` returns, with the same object). Registration assigns `tab_<n>`, adds `close` and
  `crash` listeners and starts opening the interrupt session. Each page is registered once.
- Pages the driver opens (`main`, `new_tab`) are then found by identity and renamed. Other pages
  keep `tab_<n>` and don't become active.
- `n` starts at 1 and increases with every registration. Generated ids never equal an id used
  earlier in the session. `new_tab` reserves a requested id before calling `new_page()`. `main` is
  reused only when no tabs remain.
- A closed page (`close` event) is removed; if it was active, the most recently registered remaining
  tab becomes active. With no tabs, the page tools (`navigate`, `back`, `forward`, `refresh`,
  `click`, `type`, `press_key`, `get_text`, `get_html`, `screenshot`, `evaluate`, `execute_cdp`)
  first open a new `main`.
- A crashed page (`crash` event; `close` doesn't fire) stays listed and is marked crashed. Page
  tools on it return the crashed-tab error; `close_tab` closes it even if it is the last tab.
- If an interrupt session fails to open within 5 s, log it and keep the tab without one. A pop-up
  already busy when it opens can't be interrupted, only closed; the README MUST say so.

### 4.4 Time limits

Every tool except `init_browser_session`, `list_browser_sessions`, `close_browser_session` and
`close_tab` is limited to `action_timeout_seconds`. The limit starts when the call holds its turn
and the session exists; waiting and session creation aren't counted. Run the action as a task and
wait with `asyncio.wait({task}, timeout=...)`. MUST NOT use `asyncio.wait_for` or `asyncio.timeout`
for this: they wait without a limit for a cancelled task (and `asyncio.timeout` needs Python 3.11).

On timeout, still holding the turn:
1. Cancel the task and wait for it at most 5 s. Code that runs during cancellation MUST NOT await
   anything without a limit.
2. Send `Runtime.terminateExecution` on every tab's interrupt session concurrently, 5 s in total.
   On an idle tab it does nothing.
3. If a send timed out, or no tab had an interrupt session, run the probe (§4.2).
4. Release the turn. Return the timeout error (§7), or the dropped-session error if the probe failed.

The tab and session stay open. A timed-out call returns within the limit + 15 s.

All fixed limits are module constants read at call time, so tests can shrink them:

| Wait | Limit | On expiry |
|---|---|---|
| action | `action_timeout_seconds` | steps above |
| cancel, interrupt, probe | 5 s each | continue / continue / drop |
| `networkidle` after navigation | 5 s | `settled: false` |
| selector in `get_text` / `get_html` | 5 s | not-found error |
| `list_tabs` title, per tab | 2 s | `error: "tab is unresponsive"` |
| interrupt or probe session open | 5 s | tab kept without one / probe opens later |
| browser close, `page.close()` | 5 s | continue |
| body read (§6) | 5 s | `null` |
| `close()` / cleanup in total | 10 s | return; `stop()` threads keep running |

### 4.5 Cleanup

- `close()` / `aclose()`: mark the tools closed; cancel calls in flight or waiting (they return the
  closed error); close all browsers concurrently (5 s); stop every tracked client (below); stop
  Playwright (2 s); stop and join the loop thread. Returns within 10 s. Idempotent; a second
  concurrent call waits for the first. Before first use it does nothing. Calls afterwards return the
  closed error.
- `close()` MUST NOT be called from a signal handler; the README says so. No code handles that
  case (no re-entrant submit or loop locks, no same-thread re-checks). *Why:* a handler runs on the
  thread it interrupted, which may hold the driver's locks; each fix for that case exposed a new
  timing window. A handler that calls `sys.exit()` unwinds and releases them, then `with` or the
  finalizer closes the tools.
- If the driver is never closed, the same cleanup runs on garbage collection or at interpreter exit
  through `weakref.finalize`, once, logging one WARNING. On the loop thread it is scheduled, not
  awaited. Cleanup state lives in an object with no reference to the driver; nothing reachable from
  the loop thread (its `target`, Playwright listeners) may reference the driver, or it is never
  collected.
- **Client tracking.** Every client is tracked from just before `start()` until `stop()` returns,
  including clients still starting and sessions whose close is in progress. Each `stop()` runs at
  most once (a raise counts), on its own daemon `threading.Thread`, all in parallel against the 10 s
  deadline. *Why:* at interpreter exit the default executor is already shut down. `start()` runs in
  a worker that, after it returns, stops the client itself if cleanup marked it abandoned meanwhile;
  cleanup marks clients whose `start()` hasn't returned instead of stopping them, because
  `BrowserClient.stop()` does nothing until `start()` sets `session_id`. Guard the
  started/abandoned/stopped state with a `threading.Lock`.

### 4.6 Results, errors, truncation, logging

- Success: `{"status": "success", "content": [{"json": <payload>}]}`. No tool returns images.
- Error: `{"status": "error", "content": [{"text": "Error: <message>"}]}`. Tools MUST NOT raise.
  Messages are the §7 texts; for other exceptions, the exception text, cut to its first 2,000
  characters plus the truncation suffix.
- Truncation: text longer than `max_content_chars` keeps its first `max_content_chars` code points
  plus `... [truncated <n> chars]`, where `<n>` is the number removed. Payloads that can be
  truncated always carry `truncated: bool`. For `evaluate` / `execute_cdp`, the measured text is
  `json.dumps(value, ensure_ascii=False)` (or the `repr()` string); when truncated, `result` is that
  cut string, otherwise the value.
- Logs MUST NOT contain page text or HTML, typed text, scripts, cookies, CDP params or results,
  captured URLs or bodies, or exception messages. A failure WARNING contains the tool name and the
  exception type.

### 4.7 Imports and packaging

- `import bedrock_agentcore`, `bedrock_agentcore.tools`, and the two packages in §2 MUST NOT import
  `playwright`; the first two MUST NOT import `strands`. Import Playwright on first use; its types
  only under `TYPE_CHECKING`. Importing the Strands package without `strands` installed →
  `ImportError` with the install hint.
- `pyproject.toml`: extra
  `strands-agents-browser = ["strands-agents>=1.56.0", "playwright>=1.62"]`; add `playwright` to the
  dev group; run `uv lock`. *Why 1.62:* from 1.62, cancelling a Playwright call aborts it in the
  driver; before, a timed-out `click` or `fill` still runs later, inside the next call's turn.
  `playwright install` isn't needed: the browser is remote.
- Layout: `src/bedrock_agentcore/tools/integrations/{playwright,strands}/` with `__init__.py` files;
  the split into modules is up to you. `strands/README.md` covers: install, usage, cleanup (SIGTERM,
  SIGKILL and `os._exit` skip it; suggest a SIGTERM handler that calls `sys.exit(0)`, never `close()`), one `BrowserTools`
  per user or conversation (sessions, cookies and logins are shared within an instance), sessions
  and tabs, the hook-ordering note (§4.1), stuck pop-ups (§4.3), `include` / `exclude`, limits,
  screenshots, and `network_intercept` (§6).

## 5. Tools

Every tool except `list_browser_sessions` takes `session_name: str | None = None` (required on
`init_browser_session`). Timeouts and delays are positive integers in milliseconds. Arguments the
model omits (or passes as `None`) MUST NOT be passed to Playwright. Docstrings adapt the reference's.

| Tool | Arguments | Behaviour | Payload |
|---|---|---|---|
| `init_browser_session` | `session_name`, `description` | §4.2 | `{session_name, description}` |
| `list_browser_sessions` | — | reads the registry; no turn, no drop check | `{sessions: [{session_name, description, tab_count, active_tab_id}], total_sessions}` |
| `close_browser_session` | — | §4.2 | `{message: "Closed session <name>"}` |
| `navigate` | `url` (non-empty) | `goto(url)`, then `networkidle` (5 s, best-effort); errors per §5.1 | `{message: "Navigated to <url>", url: page.url, title, status, settled}`; `status` is the response's HTTP status or `null` |
| `back` / `forward` | — | `go_back` / `go_forward` with `wait_until="commit"`, then `networkidle` as `navigate`. With no history: no-op, success | `{message: "Navigated back"/"Navigated forward", url, settled}` |
| `refresh` | — | `reload`, then `networkidle` as `navigate` | `{message: "Page refreshed", url, settled}` |
| `click` | `selector`, `timeout` | `page.click` | `{message: "Clicked element: <selector>"}` |
| `type` | `selector`, `text`, `clear=True`, `delay`, `timeout` | on `page.locator(selector).first`: `fill(text)` if `clear` and no `delay`; else `fill("")` if `clear`, then `press_sequentially(text)`; `delay` / `timeout` passed only when given | `{message: "Typed text into <selector>"}` (never the text) |
| `press_key` | `key` | `page.keyboard.press` | `{message: "Pressed key: <key>"}` |
| `get_text` | `selector` | selector: `locator(selector).first.inner_text(timeout=5000)`. None: the body's `innerText` sliced inside the page (no `body` → `documentElement.textContent`) | `{text, truncated}` |
| `get_html` | `selector` | selector: `locator(selector).first.inner_html(timeout=5000)`. None: `page.content()` | `{html, truncated}` |
| `screenshot` | `path`, `full_page=False` | see below | `{message: "Screenshot saved as <abs path>", path: <abs path>}` |
| `evaluate` | `script`, `arg` | `page.evaluate(script[, arg])`; on `Illegal return statement`, retry once as `"(function() {\n" + script + "\n})()"` (newlines, so a trailing `//` comment can't swallow the close) without `arg` and add `wrapped: true`. The result is the value if `json.dumps(value, allow_nan=False)` succeeds and it holds no tuples (Playwright returns `URL` as a tuple; walk iteratively, since cyclic JS objects come back as cyclic dicts); otherwise `repr()` | `{result, truncated}` (+ `wrapped`) |
| `new_tab` | `tab_id`, `url` (each non-empty if given) | duplicate id → error; reserve id; `new_page()`; rename; make active; navigate as `navigate` if `url`. Navigation error → close the tab (5 s), restore the previous tab, return the error. Timeout → keep the tab active; the error ends with ` The new tab <id> was kept.` | `{tab_id, message: "Created tab <id> and made it active"}` + `navigate` fields if `url` |
| `switch_tab` | `tab_id` | `bring_to_front()` (failure logged, not returned) | `{tab_id, url}` |
| `close_tab` | `tab_id` (default: active) | last tab → error unless crashed; `page.close()` (5 s); remove the tab and pick the new active tab when it returns | `{closed_tab_id, active_tab_id}` |
| `list_tabs` | — | titles fetched concurrently, 2 s each; a failed, timed-out or crashed tab gives `{url, active, error}` | `{tabs: {<id>: {url, title, active}}}` |
| `get_cookies` | `urls` | `context.cookies(urls)`; `[]` treated as `None` | `{cookies}` |
| `set_cookies` | `cookies` (non-empty list) | `context.add_cookies`. The description MUST say each cookie needs `name`, `value`, and `url` or `domain` + `path`; optional `expires`, `httpOnly`, `secure`, `sameSite` | `{message: "Set <n> cookie(s)"}` |
| `network_intercept` | `action="start"`, `pattern`, `capture_bodies=False` | §6 | §6 |
| `execute_cdp` | `method`, `params` | a new `context.new_cdp_session(page)`, `send(method, params or {})`, `detach()` in `finally` (5 s). Any method | `{result, truncated}` |

**Screenshot.** `path` omitted → `screenshot_<UTC yyyymmddTHHMMSS>_<8 hex>.png`. Given → relative,
no `..`, ends in `.png`, `.jpg` or `.jpeg` (case-insensitive), and resolves inside `screenshot_dir`;
otherwise an error and nothing written. Take the bytes with
`page.screenshot(type="png"|"jpeg", full_page=...)`, then, in `asyncio.to_thread`, create missing
directories, check the resolved path again, and write with
`os.open(path, O_WRONLY|O_CREAT|O_TRUNC|O_NOFOLLOW)`. An existing file is overwritten. The image
is never returned to the model.

### 5.1 Navigation errors

For `navigate` and `new_tab`'s navigation: if the exception text contains a code below (first match
in this order), the message is fixed; `<url>` is the argument.

| Code | Message |
|---|---|
| `ERR_NAME_NOT_RESOLVED` | `Could not resolve domain '<url>'. The website might not exist or a network connectivity issue.` |
| `ERR_CONNECTION_REFUSED` | `Connection refused for '<url>'. The server might be down or blocking requests.` |
| `ERR_CONNECTION_TIMED_OUT` | `Connection timed out for '<url>'. The server might be slow or unreachable.` |
| `ERR_SSL_PROTOCOL_ERROR` | `SSL/TLS error when connecting to '<url>'. The site might have an invalid or expired certificate.` |
| `ERR_CERT_` | `Certificate error when connecting to '<url>'. The site's security certificate might be invalid.` |

## 6. `network_intercept`

Records requests passively from Playwright events; it never routes, pauses or changes requests.

| `action` | `pattern` | Behaviour | Payload |
|---|---|---|---|
| `start` | required | start recording (all tabs, including later ones); already active → update `capture_bodies`, keep the buffer | `{pattern, message: "Recording requests matching <pattern>"}` |
| `read` | optional (all) | return finished entries, oldest first, and remove them | `{captures: {<pattern>: {requests, pending, remaining, dropped, active: true}}}` |
| `stop` | optional (all) | stop; still-pending requests become entries; return as `read` | as `read`, `active: false`, `pending: 0`, `remaining: 0` |

- **Matching:** `fnmatch.fnmatchcase(request.url, pattern)`: `*` matches anything including `/`,
  `?` one character, `[abc]` a class; no normalisation, and query strings are part of the URL.
  *Why `fnmatchcase`:* `fnmatch` ignores case on Windows.
- **Listeners:** subscribe `request`, `response`, `requestfinished` and `requestfailed` on the
  context when the session's first pattern starts; unsubscribe when the last stops or the session
  closes. *Why:* while subscribed, Playwright keeps an object per request (≈ 100 MB after 6,000
  requests). Handlers never take the turn and never raise into Playwright.
- **What is recorded:** requests whose `request` event arrives while a matching pattern is active,
  each redirect hop on its own URL, plus hops whose `redirected_from` was recorded. WebSockets
  aren't recorded; service-worker requests may appear with `tab_id: null`.
- **Finalising:** state is per (request, pattern). A pair is finalised by the first of
  `requestfinished`, `requestfailed`, its tab closing (`failure: "tab closed"`), or `stop` of that
  pattern (`failure: "in flight at stop"`); later events are ignored. Response fields come from the
  `response` event; never `await request.response()` for a pending request.
- **Entry fields** (all always present): `method`, `url`, `resource_type`, `status`,
  `status_text`, `content_type`, `tab_id`, `started_at` (UTC ISO 8601), `duration_ms` (int),
  `failure` (`request.failure`, the two strings above, or `null`; a 4xx/5xx has `failure: null`),
  `request_body`, `response_body`, `truncated`. Headers are never recorded.
- **Bodies** (only for patterns with `capture_bodies`, else `null`): read once per request in the
  `requestfinished` handler, 5 s each. Textual types (`text/*`, `application/json`,
  `application/xml`, `application/javascript`, `application/x-www-form-urlencoded`, `*+json`,
  `*+xml`; matched case-insensitively, parameters ignored) are decoded as UTF-8 with replacement;
  response size limits below. Other types give
  `"<binary, N bytes>"` (request: `len(post_data_buffer)`; response: `sizes()["responseBodySize"]`,
  bytes on the wire) and aren't read. No body and no content type → `null`. Unreadable → `null`.
- **Text response size limits:** `responseBodySize` is the size on the wire, but `body()` returns
  the decoded body; a compressed response decodes to more, and a cache hit reports 0.
  - Uncompressed (no `Content-Encoding`, or `identity`) with a non-zero size: over 1 MiB isn't
    read and gives `"<text, N bytes>"`.
  - Compressed: read only when the size on the wire is ≤ 64 KiB, then give `"<text, N bytes>"`
    (N decoded) if the decoded body is over 1 MiB; otherwise don't read and give
    `"<text, compressed N bytes>"`.
  - Size 0 (e.g. from cache): use `Content-Length` and the rules above; without it, don't read and
    give `"<text, size unknown>"`.
- **Limits:** `url` and bodies keep 2,000 chars (§4.6 suffix, `truncated: true`). 200 entries per
  pattern; when full the oldest is evicted and counted in `dropped` (reset once returned). One
  budget of `max_content_chars` for the returned entries, counted as the sum of
  `len(json.dumps(entry, ensure_ascii=False))`, filled pattern by pattern in start order. If
  nothing fits, return one entry (the oldest of the first pattern that has any) with each body cut
  to fit. `stop` discards what doesn't fit and adds it to `dropped`. Don't re-serialise the payload
  per entry.
- **Errors:** missing or empty `pattern` on `start`; more than 10 active patterns (restarting an
  active one is allowed); `read` / `stop` naming an inactive pattern, even when nothing is active.
  With nothing active, `read` / `stop` without a pattern return `{captures: {}}`.
- Closing a session discards its buffers.
- The docstring and README MUST give the matching rules with examples `*/api/*`, `*.json*`,
  `https://example.com/*`, and say recording is passive and what isn't recorded.

## 7. Error messages

Shown after `Error: ` (§4.6). Lists are comma-separated, in order of creation, or `none`.

| Case | Message |
|---|---|
| unknown session | `Session '<name>' not found. Open sessions: <names>. Create it with init_browser_session.` |
| duplicate session | `Session '<name>' already exists.` |
| invalid session name | `session_name must be 10-36 characters of lowercase letters, digits and hyphens.` |
| dropped, named | `Session '<name>' lost its connection to the browser and was closed. Create a new session with init_browser_session.` |
| dropped, default | `Session 'default' lost its connection to the browser and was closed. The next call starts a new default session.` |
| closed (named) | `Session '<name>' was closed.` |
| tools closed | `The browser tools have been closed.` |
| timeout | `<tool> timed out after <n:g> s; the page may be unresponsive. Try close_tab or close_browser_session.` |
| `close_tab` timeout | `close_tab timed out; the page may be unresponsive. Try close_browser_session.` |
| unknown tab | `Tab '<id>' not found. Open tabs: <ids>.` |
| `close_tab()` with no tabs open | `No tab is open.` |
| duplicate tab | `Tab '<id>' already exists.` |
| last tab | `Cannot close the last tab '<id>'. Use close_browser_session.` |
| crashed tab | `Tab '<id>' crashed. Close it with close_tab.` |
| selector not found | `Element with selector '<s>' not found on the page. Please verify the selector is correct.` |
| bad argument | `<arg> must be <rule>.` (e.g. `timeout must be a positive integer (milliseconds).`) |
| screenshot path | `path must be relative, end in .png, .jpg or .jpeg, and stay inside the screenshot directory.` |
| no browser context | `The AgentCore browser session has no browser context.` |
| pattern missing | `pattern is required for action 'start'.` |
| too many patterns | `Too many active patterns (max 10). Stop one first.` |
| inactive pattern | `Pattern '<pattern>' is not active. Active patterns: <patterns>.` |
| Playwright missing | `playwright is not installed. Run: pip install 'bedrock-agentcore[strands-agents-browser]'` |

## 8. Tests

Three tiers.

**Conventions**
- Add `__init__.py` to every new test directory, including `tests/bedrock_agentcore/tools/integrations/`
  and `tests_integ/tools/integrations/`; otherwise test packages named `strands` / `playwright`
  shadow the real ones. Don't add any `conftest.py` (CI's integration gate blocks PRs that change
  one); put shared fakes in a `_harness.py` module.
- Call tools directly (`await browser.navigate(...)`) to check result shapes: Strands turns a raised
  exception into the same `Error: ...` text, which would hide a tool that raises.
- Fakes are `create_autospec` of the real Playwright classes, so wrong method or keyword names fail,
  with a real event emitter (sync handlers inline, async ones as tasks) and the real Playwright
  error classes. Inject them only through `BrowserClient` and one module-level function that starts
  Playwright.
- Ordering uses barriers, never sleeps. Barriers cross threads (`loop.call_soon_threadsafe` +
  `threading.Event`), and every wait is capped at 5 s so a bug fails rather than hangs.
- Shrink the §4.4 constants in tests; one test pins their real values. No unit test (other than
  subprocess tests) takes over 2 s; the tier runs in under 60 s.

**Unit tier** (`tests/bedrock_agentcore/tools/integrations/`), mocked:
- every tool: success and error shapes exactly; never raises; validation; omitted arguments not
  passed; each §5 rule; each §5.1 code; each §7 message with its triggering case
- tool specs: names, argument names and required sets as §5; `tools` order; `include` / `exclude`
- §2 constructor errors; `start_session` / `stop_session` / `get_client`; behaviour after `close()`;
  `region=None` falls back to `boto3.Session().region_name`; `start_options` keys reach `start()`;
  `screenshot_dir` is resolved at construction (files land there after a `chdir`)
- §2 `PlaywrightBrowser`: methods return the payload and raise `ValueError` / `RuntimeError` whose
  text has no `Error: ` prefix; sync and async context managers close it
- §4.1: one session from 5 concurrent first calls, from 5 threads with their own loops; issue order
  kept, including an Agent turn emitting `[click, get_text]` with the concurrent executor and
  `init_browser_session` then `navigate` on that name; caller cancellation releases the turn;
  boto3 calls and every Playwright call run on the expected threads; two named sessions are created
  in parallel (the registry lock isn't held during creation); a failed creation lets the next
  queued call retry; the package source has no `nest_asyncio`, `set_event_loop` or Playwright `_impl`
- §4.2: creation steps and failure cleanup; close order and 5 s limit; drop found at turn start,
  after a failure, and by queued calls; background close doesn't block the call; with call 1 held
  at a barrier until the rest are queued: `[slow, close(x), init(x), navigate(x)]` navigates on the
  new `x`, `[close(x), navigate(x)]` gives the closed error, `[close(), navigate()]` creates a new
  default, `init(x)` on a dead registered `x` gives the dropped error, and a drop on `default`
  with two queued calls gives one dropped error and exactly one new `BrowserClient.start`; the same
  sequences without the barrier give the same results; an old `x`'s background close finishing
  after `init(x)` leaves the new `x` registered with no record; probe on a frozen
  connection, including when the probe session failed to open at connect; `"default"` is the same
  session as `None`; `close_browser_session` on a missing name succeeds without creating it, on a
  dropped one succeeds and stops the client, and returns after 10 s when `stop()` hangs
- §4.3: one entry and one interrupt session per page although `page` fires for `new_page()`; ids
  never repeat (including a closed caller-chosen `tab_2`); pop-ups not activated; active tab after
  a close; crash handling, including closing a crashed last tab; a pop-up arriving during
  `new_tab(tab_id=...)` doesn't take the id; `main` reused only when no tabs remain; page tools open
  a new `main` when none remain; a tab whose interrupt session doesn't open within 5 s is kept and
  skipped by the interrupt
- §4.4, for each limited tool with the call that hangs for it (`network_intercept` and `list_tabs`
  need a hanging earlier call or a limit under 2 s): the timeout message; interrupt on every tab;
  probe only when §4.4 step 3 says; turn released after the interrupt; tab and session kept;
  a cancellation that swallows `CancelledError` still returns within limit + 15 s; waiting and
  creation not counted; exempt tools not limited
- §4.5: `close()` with three `stop()` calls that must meet at a `threading.Barrier(3)` (proves
  parallel, on daemon threads, not executor workers); returns at the deadline with one `stop()`
  hung; `stop()` deferred until `start()` returns; second concurrent `close()` waits; GC of an
  unclosed driver with listeners registered (check a `weakref` dies first); subprocesses: SIGINT
  during `start()` and during connect, and exit without `close()`, each stop the session (fake
  client writes a marker file); `close()` cancels a running call, and it and a queued call get the
  closed error; `close()` before first use starts no loop thread; the finalizer running on the loop
  thread schedules cleanup without deadlocking and warns once
- §4.6: exact truncation (boundary, non-BMP characters, `repr` path, 2,000-char exception text);
  logs with sentinel strings in every sensitive input (including the WebSocket URL and SigV4
  headers) never appear
- §4.7: imports in subprocesses with `playwright` or `strands` blocked
- §6: every rule above, including races with barriers (a body read in progress while `stop` runs;
  entries finishing during `read`), listeners subscribed only while a pattern is active, matching
  case-sensitively even with `os.path.normcase` patched to lower-case, and `read` of 2,000 large
  entries growing linearly, not quadratically

**Local Chromium tier** (`tests/bedrock_agentcore/tools/integrations/local_browser/`): real
headless Chromium started as a subprocess (`--headless=new --remote-debugging-port=0`, bound to
127.0.0.1; not `chromium.launch()`, which turns off the back/forward cache), a fake `BrowserClient`
returning its CDP URL, and pages from an `http.server` on 127.0.0.1. Skipped when Chromium isn't
installed. Cases:
1. `evaluate("while(true){}")` times out; `get_text` on the same tab then works
2. two navigations, then `back` and `forward` succeed (back/forward cache)
3. a page polling every 200 ms gives `settled: false`
4. `chrome://crash` gives the crashed-tab error; `list_tabs` shows it
5. `window.open` adds an inactive `tab_<n>`
6. killing Chromium gives the dropped-session error
7. `SIGSTOP` on Chromium during an action gives the dropped-session error via the probe, within the
   limit + 15 s (then `SIGCONT`)
8. a timed-out `click` whose element appears afterwards is never performed
9. `.png` and `.jpg` screenshots have the right magic bytes; a symlink swapped into the path isn't
   followed
10. `network_intercept` records XHRs with bodies and a 302 → 200 chain
11. a busy pop-up while the active tab is idle: the next timeout frees it, and `list_tabs` reports
    it unresponsive instead of failing
12. a pop-up already busy when it opens can be closed with `close_tab`
13. `get_text()` on a frameset page and on a multi-MB page returns well within its limit
14. `close()` while Chromium is stopped with `SIGSTOP` returns within 10 s (then `SIGCONT`)

Add a job to `.github/workflows/ci.yml` that runs `uv sync --dev`,
`uv run playwright install --with-deps chromium` and this tier on Python 3.10, so it runs on every
PR. Workflow changes need maintainer approval; say so in the PR.

**AWS integration tier** (`tests_integ/tools/integrations/strands/`): `@pytest.mark.integration`
(register the marker in `pyproject.toml`), region from `BEDROCK_TEST_REGION` (default `us-west-2`),
`session_timeout_seconds=900`. Start the module with `pytest.importorskip("playwright")` and skip
without AWS credentials, so local runs without the extra skip cleanly. Tests MUST be safe under
pytest-xdist (CI runs `-n auto`).
- the §2 snippet, asserting only that a `navigate` call succeeded (not the model's wording)
- every tool called directly against `https://example.com`, including `network_intercept`
  `start` → `navigate` → `read` returning the page request
- afterwards, the session ids this test started (recorded by wrapping `BrowserClient.start`) are
  absent from `list_sessions(browser_id="aws.browser.v1", status="READY")`, paged through
- a session stopped through the AWS API mid-test: the next call gives the dropped-session error
- `close()` with two sessions open: both are `TERMINATED` per `get_browser_session`
- a subprocess that exits without `close()`: its session gets stopped
- two named sessions used in parallel by an Agent with the concurrent executor
- `evaluate("while(true){}")` on a remote page times out, then `get_text` on that tab works

CI's `integration-testing.yml` already runs `tests_integ/tools` (the `tools` matrix group) with AWS
credentials, but doesn't install Playwright. Set that group's `extra-deps` to `"playwright"` (no
`playwright install`: the browser is remote) so this tier runs on every PR. Also run it locally and
put the result in the PR.

## 9. Definition of done

- `uv run pre-commit run --all-files` and `uv run pre-commit run --hook-stage pre-push --all-files`
  pass (ruff, bandit, tests, the 90% coverage gate).
- The new packages alone have ≥ 90% coverage, and the unit and local tiers pass 10 runs in a row.
- README contents, the `pyproject` extra with `uv.lock`, and the docstring §6 requires are
  checked in review, not by tests.
- The PR lists behaviour differences from the reference, includes the integration-tier result,
  links the issue for this work (create one if none is given) and opens one for TypeScript parity.
  Conventional commit `feat(tools): ...`. Don't merge.
