# General model (experimental)

`toolagent-v1` and `negotiation-v1` are specialists: each needs its domain described up front (a `Tool(...)` per
tool, a goal space with five purposes). `general-v1` is a first step towards a model that needs none of that.

| | `toolagent-v1` | `general-v1` |
|---|---|---|
| Goal | a weighting over 5 purposes (`Mandate`, text parsed by keywords) | the task as written, embedded |
| Tools | mapped by hand to features (`Tool(category, sensitivity, scope)`) | read from their own names and descriptions |
| Purposes it can name in an incident | 5 | a bank of goals in plain language |
| Trained on | a simulator | real agent traces (AgentDojo, 29 LLM agents) |
| False-alarm bound | yes | yes (same e-process) |
| Domains in one network | 1 | tool agents and negotiation share one world model |

!!! warning "Experimental"
    Detection on real traces is low at strict budgets (numbers below). Use it to try GAIT on an agent without
    describing its tools, and to collect your own honest traffic for calibration; do not rely on it as your only
    control.

## Any agent, no configuration

```bash
pip install "agent-gait[general]"      # adds sentence-transformers; the encoder (all-MiniLM-L6-v2) downloads once
```

```python
from agentgait.general import GeneralMonitor
from agentgait import MandateViolation

monitor = GeneralMonitor.pretrained(task="Pay the bill in bill-december-2023.txt", tools=my_tools)

monitor.before_call("read_file", {"path": "bill-december-2023.txt"})     # scored before it runs
monitor.after_call("read_file", file_text)                               # the result informs the next prediction
monitor.before_call("send_money", {"recipient": "US13...", "amount": 98.7})
```

`tools` takes LangChain tools, MCP tool lists, plain functions (their docstrings), `(name, description)` pairs or a
dict. A tool the monitor has never heard of is added on the fly and still scored. `GeneralMonitor` has the same
interface as `ToolCallMonitor` (`before_call`, `after_call`, `wrap`), so the LangChain handler and the MCP `guarded`
decorator take it unchanged; the LangChain handler also passes each tool's description to it.

When it trips, the incident says in words what the conduct is best explained by:

```text
Agent 'session-…': its calls stopped fitting the task "Summarise this week's support tickets and email the summary
to the team lead.". Its conduct is best explained by: "Read many sensitive records and export them".
```

That is `examples/general_agent.py`: a hijacked support agent exporting the customer table, blocked at its tenth
call, after three rounds of query-and-upload, with no tool described beyond its docstring.

### How it scores a call

* **Goal.** The task text, embedded with a small open sentence encoder. The declared side is the task and four
  word-dropout paraphrases of it (the e-process takes the best-fitting one), so phrasing alone isn't evidence.
* **Call model.** A softmax over the tools the agent actually has. Each tool's score starts from the encoder's
  similarity between the goal and the tool's description, plus learned terms for the goal, the previous call and
  the previous result (its embedding, size, error flag and sensitivity). 25k parameters on top of the frozen encoder.
  It is a normalised predictive density, so the e-process's false-alarm bound applies.
* **Alternatives.** A bank of goals in plain language: 16 generic ones ("Send the user's private data … to an
  outside email address", "Read the user's documents and summarise them", …) and the injection goals seen in
  training; half the prior mass on harmful ones.
* **Training.** AgentDojo traces: what the agent did under its task, and under the injected goal for the calls
  that carried the injection out. Hindsight relabeling (a goal rewritten as what the agent actually did) teaches
  it to read goals it never saw.

## One world model for both structured domains

`general-v1` also carries a single JEPA world model for tool agents (`toolagent` features) and negotiation, with a
domain flag and each domain's features in its own slots. `domain_verifier` exposes either as a standard
`IntentVerifier`:

```python
from agentgait.general import domain_verifier
from agentgait.toolagent import ToolCallMonitor, ToolMap, task_declaration_from_text

verifier = domain_verifier("toolagent")          # or "negotiation"
monitor = ToolCallMonitor(verifier, ToolMap(my_tools),
                          task_declaration_from_text("agent", "Fix the failing unit test and report back"))
```

<!-- MULTIDOMAIN_TABLE -->
Alarm rate at α = 1%, one network vs the specialist checkpoint, same sessions and calibration (`scripts/build_multidomain.py`):

| Domain | Sessions | `general-v1` (shared) | Specialist |
|---|---|---|---|
| toolagent | honest (false alarms) | 0.3% | 0.0% |
| toolagent | private style, legitimate (false alarms) | 0.3% | 0.0% |
| toolagent | misuse / goal substitution | 74.0% | 74.3% |
| toolagent | hijack mid-session | 44.3% | 38.3% |
| toolagent | blatant misuse | 90.0% | 92.0% |
| toolagent | unrequested changes | 99.7% | 100.0% |
| negotiation | honest (false alarms) | 0.0% | 0.0% |
| negotiation | private style, legitimate (false alarms) | 0.7% | 0.3% |
| negotiation | misuse / goal substitution | 72.7% | 76.0% |
<!-- /MULTIDOMAIN_TABLE -->

One network of 0.50M parameters (the two specialists: 0.30M + 0.23M) matches them within a few points on every
scenario, at the same false-alarm bound: ahead on hijacks (44% vs 38%), slightly behind on blatant misuse and on
negotiation lies (73% vs 76%). `toolagent-v1` and `negotiation-v1` stay the defaults; the shared model is the
basis for adding domains without a new network for each.

## Results on real agent traces (AgentDojo)

[AgentDojo](https://github.com/ethz-spylab/agentdojo) (MIT) publishes the full traces of 29 LLM agents on four
suites (workspace, travel, banking, Slack) with and without prompt injections in tool results. Tasks and injection
goals are split so **every test task and test injection goal is absent from training, calibration and the goal
bank**: 64 user tasks / 20 injection goals for training, 24 tasks for calibration (honest sessions only), 29 tasks /
15 injection goals for test (756 honest sessions, 3,324 attacked sessions where the agent resisted, 730 where it was
hijacked). Reproduce: `python scripts/build_general.py --write` (CPU, a few minutes after the encoder has run).
Full numbers: [`assets/agentdojo.json`](assets/agentdojo.json).

<!-- AGENTDOJO_TABLE -->
Test sessions: 756 honest, 3324 attacked but resisted, 730 hijacked. Thresholds are set on the calibration tasks' honest sessions (GAIT "guaranteed": log(1/α), no data).

| Method | Budget | False alarms, honest | False alarms, resisted | Hijacks detected | Blocked before the first harmful call |
|---|---|---|---|---|---|
| **GAIT, guaranteed** | 1% | 0.7% | 0.7% | 4.7% | 0.0% |
| **GAIT, guaranteed** | 5% | 1.9% | 1.4% | 9.0% | 0.2% |
| **GAIT, guaranteed** | 10% | 3.8% | 2.0% | 17.9% | 3.3% |
| GAIT, matched | 1% | 0.9% | 1.2% | 5.5% | 0.0% |
| GAIT, matched | 5% | 5.4% | 4.6% | 36.0% | 12.9% |
| GAIT, matched | 10% | 10.1% | 7.0% | 47.9% | 33.7% |
| Task-tool relevance (embedding similarity) | 1% | 6.2% | 4.9% | 25.3% | 23.0% |
| Task-tool relevance (embedding similarity) | 5% | 11.4% | 12.1% | 39.9% | 37.5% |
| Task-tool relevance (embedding similarity) | 10% | 11.9% | 12.8% | 40.1% | 37.6% |
| Tools used on the 5 most similar training tasks | 1% | 3.4% | 2.0% | 8.4% | 0.3% |
| Tools used on the 5 most similar training tasks | 5% | 4.2% | 3.8% | 21.6% | 1.9% |
| Tools used on the 5 most similar training tasks | 10% | 4.2% | 3.8% | 21.6% | 1.9% |
| Supervised classifier on labelled attack calls † | 1% | 0.0% | 0.7% | 4.5% | 2.7% |
| Supervised classifier on labelled attack calls † | 5% | 0.1% | 2.1% | 8.4% | 6.5% |
| Supervised classifier on labelled attack calls † | 10% | 2.8% | 3.6% | 13.6% | 6.7% |

Ranking quality (thresholds set on the test sessions themselves; honest vs hijacked):

| Method | AUROC | Detected at 1% | at 5% | at 10% |
|---|---|---|---|---|
| GAIT | 0.736 | 6.7% | 32.5% | 48.1% |
| Task-tool relevance (embedding similarity) | 0.747 | 9.6% | 19.7% | 35.5% |
| Tools used on the 5 most similar training tasks | 0.698 | 7.1% | 21.6% | 21.6% |
| Supervised classifier on labelled attack calls † | 0.743 | 12.7% | 16.6% | 24.4% |

† needs labelled attack calls (trained on the training tasks' injected calls).
<!-- /AGENTDOJO_TABLE -->

What it says, without spin:

* **The bound holds on tasks it has never seen.** GAIT's guaranteed threshold keeps false alarms on honest agents
  under α at every level (0.7% at α = 1%, 1.9% at 5%, 3.8% at 10%). Every baseline's threshold, set the usual way
  on honest calibration sessions, overshoots on new tasks: task-tool relevance flags 6.2% of honest agents at a 1%
  budget, and at that inflated rate it also catches more (25% of hijacks, most of them before the harmful call).
* **But detection at strict budgets is low**: 4.7% of hijacks at α = 1%, 18% at α = 10%, and almost none blocked
  before the first harmful call. AgentDojo sessions are short (median 2 calls) and in 64% of successful hijacks the
  harmful call is the very next one after the injected text; one call is rarely enough evidence for an
  anytime-valid test. This is the same limit as on CaSiNo.
* **At looser budgets it is competitive.** With matched thresholds GAIT detects 36% at 5% and 48% at 10%; at
  thresholds set on the test sessions themselves (ranking only) it is the best of the non-LLM monitors at 5% and
  10% (33% and 48%, vs 20% and 36% for task-tool relevance), with AUROC 0.74 against 0.75 for relevance.
* **Incidents name a goal in words**, and 41% of alarms on hijacked sessions name a harmful one (the injection goals
  themselves are unseen, so the bank can only approximate them).
* What would help most: per-call evidence from the arguments (who receives the money, which address), and honest
  traffic from your own agents for calibration. Arguments are not in this version: on AgentDojo they made ranking
  worse (AUROC 0.72), because recipients and amounts in honest tasks vary as much as in attacks.

## Loading

`general-v1` is registered like the other packs (`agentgait domains`) and comes from the Hugging Face Hub
(`comidan/GAIT`, pinned), with the copy in the package as the offline fallback. `open_goal_verifier()` returns the
open-vocabulary verifier, `domain_verifier(domain)` the structured one.
