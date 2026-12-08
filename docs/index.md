![GAIT](assets/logo-light.svg#only-light){ width="280" }
![GAIT](assets/logo-dark.svg#only-dark){ width="280" }

# Intent verification for AI agents

**An agent can fabricate what it declares. It cannot fabricate how it moves.**

An agent is told what to do: a task, a mandate, or an objective it declared to another agent. Prompt injection, a
compromised tool or a misaligned model can make it pursue something else while every single action still looks
permitted. Permissions check calls one by one; content filters read text. Neither checks whether the conduct, as a
whole, serves what was declared.

GAIT does. A small goal-conditioned **world model** predicts what an agent genuinely pursuing the declared objective
would do next; **inverse planning** recovers the objective that best explains what it actually did; the divergence
accumulates in an **anytime-valid test**, so false alarms are bounded over the whole session. When the evidence
crosses the threshold, the next action is blocked and the incident says what the agent was pursuing instead.

<div class="grid cards" markdown>

* **[Getting started](getting-started.md)**: install, then check an agent in a few lines.
* **[Tool-using agents](tool-agents.md)**: LangChain, LangGraph, MCP or plain functions, checked against their task.
* **[Negotiation and offers](negotiation.md)**: agent-to-agent protocols where each move is an offer.
* **[Your own domain](custom-domains.md)**: goal space, honest traces, a world model, a domain pack.
* **[How it works](concepts.md)**: the world model, declarations as goal sets, the test and its guarantee.
* **[Benchmarks](benchmarks.md)**: every number, every baseline, including where GAIT does not help.

</div>

## Bundled domains

| pack | agents | declared objectives | private style |
|---|---|---|---|
| `toolagent-v1` | tool-using agents in any framework | research, build, report, collect, transfer | diligence |
| `negotiation-v1` | suppliers in a procurement negotiation | price, duration, lead time, volume | firmness |

More can be installed as packages (`agentgait domains` lists them).

## What it is not

* Not a replacement for permissions or data-loss prevention: deny what must never happen.
* Not a lie detector for text. It scores conduct, so it needs interactions long enough to carry evidence.
* Not a verdict: an incident is evidence for a human to act on.

Apache-2.0. The methods are the subject of a patent application by the author; the licence grants every user a
patent licence for this software.
