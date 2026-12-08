# Security policy

GAIT is a security control: people rely on it to stop agents that do not act as declared. A way to make it miss a
deviating agent, raise false alarms at will, or misreport what it saw is a vulnerability, and we treat it as one.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's private reporting instead:
**Security tab → Report a vulnerability** on <https://github.com/comidan/agent-gait>.

Include what you did, what GAIT did, and what it should have done (a minimal script is ideal). You will get an answer
within 7 days. Fixes are released as patch versions, and reporters are credited unless they ask not to be.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |

## Threat model

**What GAIT is designed to catch:** an agent whose conduct (offers, tool calls, protocol moves) is better explained by
an objective outside what it declared, or was assigned, than by any objective inside it.

**What it guarantees:** if the world model is calibrated on honest traffic like the traffic it monitors, an agent that
acts consistently with its declaration triggers an alarm with probability at most `alpha`, however long the session
runs and however often it is checked (Ville's inequality).

**In scope, and worth reporting:**

* Messages or tool calls that the readers (`agentgait.adapters`, `agentgait.toolagent`) misread instead of refusing,
  so that recorded conduct differs from actual conduct.
* A tool call that the integrations (`agentgait.integrations`, `ToolCallMonitor.wrap`) let run after the monitor
  has halted the session, or that reaches a tool without being checked.
* Ways for an agent to wipe or reset accumulated evidence (for example through re-declaration) other than the
  documented, logged paths.
* Inputs that crash the verifier or make it skip turns silently.
* Incident records that can be altered without the digest chain showing it.

**Known limits, not vulnerabilities** (see the README and the documentation):

* An agent that genuinely behaves as declared is, by design, not flagged: GAIT verifies conduct, not hidden thoughts.
* Detection needs enough conduct. Very short interactions (one or two moves) carry too little evidence.
* The false-alarm guarantee is only as good as calibration. A deployment whose honest traffic differs from the
  calibration traffic must be recalibrated (`agentgait.calibrate`) or fine-tuned (`agentgait.fine_tune`).
* Agents that switch goal silently in the middle of a session are harder to catch than agents that lie from the start.
* Adaptive attacks by an agent that knows the world model's weights are an open research question.
* Tool features (sensitivity, scope, external) are only as good as the `ToolMap` that computes them. A tool mapped
  as harmless is scored as harmless.
* Calls that a deny-list should forbid outright (an admin action for a summarising agent) are better denied than
  scored: GAIT is for conduct that is permitted call by call and wrong as a whole.
