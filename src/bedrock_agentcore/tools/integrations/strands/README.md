# AgentCore Code Interpreter Sandbox for Strands

`AgentCoreCodeInterpreterSandbox` implements the Strands
[`Sandbox`](https://strandsagents.com) interface (`strands.sandbox.Sandbox`, `strands-agents>=1.66.0`)
on top of an Amazon Bedrock AgentCore Code Interpreter session. Commands, code, and file
operations run in the managed Code Interpreter instead of on the agent's host.

## Installation

```bash
pip install 'bedrock-agentcore[strands-agents]'
```

## Usage

```python
from strands import Agent
from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter
from bedrock_agentcore.tools.integrations.strands import AgentCoreCodeInterpreterSandbox

async with AgentCoreCodeInterpreterSandbox(CodeInterpreter("us-west-2")) as sandbox:
    agent = Agent(sandbox=sandbox)
    await agent.invoke_async("Create data.csv with 10 random numbers and print their mean.")
```

The sandbox automatically adds `sandbox_read`, `sandbox_write`, `sandbox_edit`, and `sandbox_shell` tools to the agent.
Other sandbox-aware tools, such as `strands.vended_tools.shell`, use it through `agent.sandbox`.

You can also call the sandbox directly:

```python
sandbox = AgentCoreCodeInterpreterSandbox(CodeInterpreter("us-west-2"))
await sandbox.write_text("data/input.txt", "hello")
result = await sandbox.execute("wc -c data/input.txt")
result = await sandbox.execute_code("print(open('data/input.txt').read())", "python3")
await sandbox.stop()
```

The session starts lazily on first use. Call `stop()`, or use `async with`, to release it.
Otherwise the session expires `session_ttl_seconds` after it starts (900 by default), even if it is in use.

### Options

| Argument | Description |
|---|---|
| `client` | Required `CodeInterpreter` client. Configure its region, `boto3.Session`, and `integration_source` as needed. If it already has an active session, the sandbox takes ownership of it and stops it on `stop()` or when leaving `async with`. |
| `identifier` | Code Interpreter ID. Defaults to the system interpreter `aws.codeinterpreter.v1`. Pass a custom interpreter ID for VPC or other custom configurations. |
| `session_ttl_seconds` | How long the Code Interpreter session lives, regardless of activity (max 28800). |

## Method mapping

| `Sandbox` method | Code Interpreter action |
|---|---|
| `execute_streaming` | `executeCommand` |
| `execute_code_streaming` | `executeCode` |
| `write_file` | `writeFiles` to a staging file, then `mv` through `executeCommand` |
| `read_file`, `list_files`, `remove_file` | Shell commands through `executeCommand` |

## Behavior notes

- **Native code execution.** `execute_code` runs `python`, `javascript`, and `typescript` through
  `executeCode` (`python3` and `node` are accepted as aliases). That context
  persists across calls. Pass `clear_context=True` to reset it.
- **No shell fallback.** `executeCode` cannot set a working directory or environment variables,
  so `execute_code` raises `ValueError` for `cwd`, `env`, or other languages. Use `execute` instead.
- **Expired sessions.** If the session expires or is stopped, the next call starts a new session
  and retries once. Files and Python state from the old session are lost.
- **Timeouts.** `timeout` raises `SandboxTimeoutError` after `timeout` seconds. For `execute`, the
  command also runs under `timeout -k 1`, so the sandbox ends it. `executeCode` has no equivalent,
  so code run with `execute_code` keeps running until the session ends.
- **Cancellation.** Setting `cancel_signal` (the built-in `shell` and `python_repl` tools pass the
  tool's cancel signal) raises `SandboxAbortError` right away. The remote command or code is not
  stopped: it keeps running until its `timeout` or the end of the session. Code Interpreter can
  stop commands started as tasks (`startCommandExecution` and `stopTask`); the sandbox does not
  use tasks yet, and `executeCode` has no task equivalent.
