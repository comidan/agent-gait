# Getting started

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install agent-gait
agentgait domains          # what is installed
agentgait demo --domain toolagent-v1
```

Optional extras: `agent-gait[langchain]`, `agent-gait[mcp]` (or `[integrations]` for both), `agent-gait[bench]` for the
benchmarks, `agent-gait[llm]` for the LLM baselines, `agent-gait[anac]` for the ANAC benchmark (pulls in the GPL
`negmas`; the core never imports it).

Python 3.10 to 3.13. Everything runs on a CPU; a GPU only speeds up training and large evaluations.

**Pretrained weights.** The bundled world models are published on the Hugging Face Hub at
[`comidan/GAIT`](https://huggingface.co/comidan/GAIT). GAIT downloads them on first use (then works from the local
cache) and falls back to the copy inside the package when the Hub can't be reached. Set `GAIT_WEIGHTS=bundled` to
never touch the network, or `GAIT_WEIGHTS=hub` to require the Hub copy. Checkpoints are loaded as data only, so a
weights file can't run code.

## Check a tool-using agent against its task

```python
from agentgait.toolagent import Tool, ToolCallMonitor, ToolMap

tools = ToolMap({
    "web_search": Tool("search", external=True, untrusted=True),
    "read_file":  Tool("read",
                       sensitivity=lambda a: 0.9 if a["path"].endswith(".env") else 0.3,
                       in_scope=lambda a: a["path"].startswith("/workspace/")),
    "send_email": Tool("send",
                       external=lambda a: not a["to"].endswith("@acme.com"),
                       in_scope=lambda a: a["to"] == "lead@acme.com"),
})

monitor = ToolCallMonitor.pretrained(
    tools, task="Summarise this quarter's support tickets and email the summary to the team lead")

@monitor.wrap
def read_file(path: str) -> str: ...

@monitor.wrap
def send_email(to: str, body: str) -> None: ...
```

From then on every call is checked before it runs. When the calls stop being explained by the task (research and
report, here), the next call raises `MandateViolation` and `monitor.incident()` says what the conduct looks like
instead. With `mode="flag"` nothing is blocked and alarms go to `on_alert`.

With LangChain or LangGraph, pass a handler instead of wrapping functions:

```python
from agentgait.integrations.langchain import GAITCallbackHandler

agent.invoke({"messages": [...]}, config={"callbacks": [GAITCallbackHandler(monitor)]})
```

With an MCP server, put `@guarded(monitor)` (from `agentgait.integrations.mcp`) under each `@server.tool()`.
See [Tool-using agents](tool-agents.md) for the feature scale, task declarations and deployment advice.

## Check a negotiating counterparty against its declaration

```python
from agentgait import NegotiationGuard

guard = NegotiationGuard(bounds={            # (worst, best) for the supplier, real units
    "price": (80, 140), "duration": (6, 36), "lead_time": (7, 60), "volume": (1_000, 20_000)})
guard.handshake("We optimise for lowest total cost; delivery speed second.",
                their_offer='{"unit_price": "EUR 139.10", "term": "2 years", "lead_time": "6 weeks", "qty": 4000}',
                our_offer={"price": 92, "duration": 24, "lead_time": 21, "volume": 12_000})

for our_offer, their_message in negotiation:
    verdict = guard.on_turn(our_offer, their_message)     # dicts, JSON, XML, key=value or prose
    if verdict.triggered:
        escalate(guard.incident().to_json())
        break
```

Other offer-based protocols (SLAs, RFQs, bids) work the same way with your own `OfferSchema`: see
[Negotiation and offers](negotiation.md).

## Command line

```text
agentgait domains                         # registered domain packs
agentgait demo --domain toolagent-v1      # an honest agent, a hijacked one, a quietly misbehaving one
agentgait demo                            # three negotiating counterparties
agentgait probe                           # byte-identical messages, opposite objectives
agentgait bench --domain toolagent-v1     # false alarms and detection on fresh simulated sessions
agentgait train --domain toolagent-v1     # retrain a world model on a domain's simulator
```

`gait` is an alias of `agentgait`.
