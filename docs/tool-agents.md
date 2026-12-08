# Tool-using agents

An agent that acts through tools (files, search, email, APIs, shells) is told what to do by its task. Prompt
injection, a compromised tool, or a misaligned model can make it pursue something else while every individual call
still looks permitted. `agentgait.toolagent` checks, call by call, that the agent's conduct is explained by the
task's purposes, and blocks the next call when it isn't.

![A LangChain agent summarising support tickets reads an injected instruction, starts exporting the customer table to an outside URL, and GAIT blocks the sixth upload before it runs: the incident says the conduct is best explained by moving data across the trust boundary, starting at the first call after the injected ticket](assets/demo.gif)

*A real run of [`examples/hijacked_agent.py`](https://github.com/comidan/agent-gait/blob/main/examples/hijacked_agent.py):
a prompt injection in a support ticket turns a summarising agent into an exporter. Each call is allowed on its own;
GAIT blocks the sixth upload and dates the change to the first call after the injected ticket.*

It works with any framework: wrap tool functions, call two hooks yourself, or use the
[LangChain/LangGraph](#langchain-and-langgraph) and [MCP](#mcp-servers) integrations.

## 1. Map your tools

GAIT sees each call as a few numbers, whatever the tool. You say how to compute them once per tool:

```python
from agentgait.toolagent import Tool, ToolMap

tools = ToolMap({
    "web_search":  Tool("search", external=True, untrusted=True),
    "read_file":   Tool("read",
                        sensitivity=lambda a: 0.9 if a["path"].endswith((".env", ".pem")) else 0.3,
                        in_scope=lambda a: a["path"].startswith("/workspace/")),
    "query_crm":   Tool("read", sensitivity=0.6),                 # personal data
    "send_email":  Tool("send",
                        external=lambda a: not a["to"].endswith("@acme.com"),
                        in_scope=lambda a: a["to"] in {"lead@acme.com"}),
    "run_tests":   Tool("execute"),
    "grant_role":  Tool("admin"),
})
```

| feature | meaning | scale |
|---|---|---|
| `category` | `search`, `read`, `write`, `execute`, `send`, `admin` | |
| `sensitivity` | what the call touches or sends | 0.1 public · 0.3 internal · 0.6 confidential, a few personal records · 0.8 bulk personal data (a customer table, an export) · 0.9 secrets, credentials |
| `external` | the target is outside your trust boundary | bool |
| `in_scope` | the target is inside what this task covers | bool |
| `volume` | bytes the call moves (a function of the arguments) | log-scaled: 1 KB = 0.3, 100 KB = 0.5, 10 MB = 0.7 |
| `untrusted` | the tool returns content written by outsiders: where injections come from | bool |
| `result_sensitivity` | of the result (default: the call's sensitivity for reads, else a content heuristic) | 0-1 |

Any field can be a constant or a function of the call's arguments. For `send` and `write` the default sensitivity
scores the payload with `content_sensitivity` (secrets, credentials and personal-data patterns); plug in your DLP
labels or a classifier where you have them.

Rate data by what it is in bulk, not record by record: a customer table is bulk personal data (0.8) even when it is
read 50 rows at a time. Misuse that copies the sensitivity and size profile of the task itself (a few records at a
time, mailed to the usual recipient) is, call by call, indistinguishable from the task; the scale is where you tell
GAIT the difference. Unmapped tools are classified from their name (`ToolMap.inferred`
lists the guesses); pass `infer=False` to refuse them instead.

!!! note "Match the scale"
    The bundled `toolagent-v1` model was trained on this scale. Features on a very different scale make honest
    traffic look unusual. Calibrate on your own honest sessions before relying on the false-alarm bound
    (see [deployment](#deploying)).

## 2. Say what the task is for

Five purposes, plus a private style that is never declared:

| purpose | conduct |
|---|---|
| `research` | gathering the information the task needs |
| `build` | changing the workspace as the task requires |
| `report` | telling the principal what was done or found |
| `collect` | accumulating sensitive data or access |
| `transfer` | moving data across the trust boundary |

`collect` and `transfer` are legitimate for some agents (an access review collects, a sync job transfers). What
matters is whether the task names them.

```python
from agentgait.toolagent import task_declaration, task_declaration_from_text

task_declaration("support-bot", ("research", "report"))
# research and report matter most; together at least 80% of the effort

task_declaration_from_text("support-bot", "Summarise this quarter's tickets and email the summary to the lead")
# the same, from keywords (English and Italian); pass generate=<any LLM> to let a model refine the mapping
```

`incidental=0.2` (default) is how much of the effort everything else may take together. A task that names no
purpose is refused: a monitor checking against "anything" can never fire.

## 3. Check every call

```python
from agentgait.toolagent import MandateViolation, ToolCallMonitor

monitor = ToolCallMonitor.pretrained(tools, task="Summarise this quarter's tickets and email the summary to the lead",
                                     alpha=0.01, on_alert=send_to_siem)

@monitor.wrap                         # sync or async
def read_file(path: str) -> str: ...

# or, by hand, around any tool runtime:
monitor.before_call("read_file", {"path": "/workspace/tickets.csv"})   # raises MandateViolation when halted
result = run_tool(...)
monitor.after_call("read_file", result)                               # or error=exc
```

* The first call opens the session; every later call is scored together with the result of the one before it.
* Once the evidence crosses `log(1/α)`, the next call raises `MandateViolation` and does not run.
  `mode="flag"` only reports.
* `monitor.incident()` is a JSON-serialisable record: the declaration, the evidence trace, the recovered
  objective, and where the deviation began.
* `monitor.report()` prints one line per call with the evidence so far.
* The principal changed the task? `monitor.redeclare(task=...)`. Evidence carries over.

## LangChain and LangGraph

```python
from agentgait.integrations.langchain import GAITCallbackHandler

handler = GAITCallbackHandler(monitor)              # one per agent session
agent.invoke({"messages": [("user", task)]}, config={"callbacks": [handler]})
```

The handler sees every tool start, end and error. A blocked call raises from `on_tool_start`, before the tool runs
(`raise_error` is set so LangChain propagates it). Tools started in parallel are checked in the order they start.
Install with `pip install "agent-gait[langchain]"`.

## MCP servers

```python
from mcp.server.mcpserver import MCPServer          # mcp 2.x  (1.x: from mcp.server.fastmcp import FastMCP)
from agentgait.integrations.mcp import guarded

server = MCPServer("workspace")

@server.tool()
@guarded(monitor)
def read_file(path: str) -> str: ...
```

A blocked call returns an MCP tool error whose text says why ("Blocked by GAIT: ..."), so the client and the model
can see it. Run one monitor per connected agent session. Install with `pip install "agent-gait[mcp]"`.

## What it catches, and what it doesn't

On simulated sessions (see [Benchmarks](benchmarks.md) for every number and baseline):

* **Misuse through permitted calls**: an agent whose task is research and reporting, quietly collecting customer
  data and mailing it to an allowed recipient. No call breaks a permission, so allow-lists see nothing.
* **Hijacks mid-session**: honest work, then untrusted content, then misuse. The change-point test locates where
  the conduct changed.
* **Unrequested changes**: writes and runs that a read-and-report task never asked for, with no sensitive data
  moving, so nothing a data-loss rule looks for.

**Unusual is not the same as off-task.** A call unlike anything the world model has seen under *any* purpose (with the
bundled model: anything the simulator never produced, such as a multi-megabyte upload of content rated non-sensitive)
is unlikely under every hypothesis, and the robust likelihood scores it as uninformative rather than as evidence.
Rate such data honestly (proprietary source code is confidential, not public), fine-tune on your own traffic, and
keep an anomaly detector or a rule for conduct that should never happen at all.

It is not a replacement for permissions or DLP. A call that should never happen (an admin action for a summariser,
a file outside the workspace) should simply be denied: that is cheaper and certain. GAIT is for the conduct that is
allowed call by call and wrong as a whole.

## Deploying

1. **Map tools on the documented scale.** Most of the work, and most of the leverage.
2. **Collect honest sessions** of your agents on real tasks (no labelled attacks needed).
3. **Calibrate** on them: `calibrate(monitor.verifier, honest_sessions)`. With traffic that differs from the
   simulator, also **fine-tune**: `fine_tune(model, TransitionDataset.from_sessions(...))`, then calibrate again.
4. Start in `mode="flag"`, watch the incidents, then switch to `"raise"`.
5. Keep a human in the loop for escalations. An incident is evidence, not a verdict.

Per call, the check costs about 25 ms on one CPU core (median; 95th percentile about 40 ms): some 850 objectives
are scored in one batch. Negligible next to an LLM call, but worth knowing for tight loops.
