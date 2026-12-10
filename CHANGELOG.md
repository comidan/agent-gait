# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-10

### Added
- **`general-v1` (experimental)**, a general model in `agentgait.general`:
  - `GeneralMonitor`: checks any tool-using agent from its task text alone. Tools are read from their own names and
    descriptions (LangChain, MCP, plain functions), no `Tool(...)` mapping; incidents name the goal the conduct is
    best explained by, in words. Same interface as `ToolCallMonitor`, so the LangChain and MCP integrations take it.
  - A goal-conditioned call model (softmax over the agent's tools, starting from the sentence encoder's
    goal-description similarity) trained on real agent traces with hindsight relabeling, tested with the same
    anytime-valid e-process.
  - One JEPA world model for tool agents and negotiation (domain flags, per-domain slots); `domain_verifier` exposes
    either as a standard `IntentVerifier`.
  - Install with `pip install "agent-gait[general]"` (sentence-transformers).
- `agentgait.datasets.agentdojo`: loads the public AgentDojo traces (29 LLM agents, 4 suites) with task- and
  injection-disjoint splits; `scripts/build_general.py` trains and evaluates on them against baselines, and
  `scripts/build_multidomain.py` trains the shared world model. Results in the docs ("General model").
- `DomainPack(space=None)` for packs without a fixed goal space.
- The LangChain handler passes each tool's description to monitors that can use it.
- Pretrained weights from the Hugging Face Hub (`comidan/GAIT`): downloaded on first use and cached, with the copy
  inside the package as the offline fallback, pinned to a Hub commit so new weights arrive with a release. `GAIT_WEIGHTS=bundled|hub|auto` chooses; `DomainPack(hub=...,
  hub_revision=...)` lets any pack publish its weights the same way. `huggingface_hub` is now a dependency.
- `examples/hijacked_agent.py`: a LangChain agent hijacked by a prompt injection in a support ticket, blocked by
  GAIT; `scripts/make_demo_gif.py` records it as the README demo.

### Changed
- Checkpoints load with `torch.load(weights_only=True)`: a weights file is data and can no longer execute code.
  Checkpoints saved by `WorldModel.save` are unaffected.

### Fixed
- LangChain integration: an intended block no longer also shows up as LangChain's "Error in callback" warning.

## [0.1.0] - 2026-12-08

First public release.

### Verification engine
- Goal-conditioned JEPA world model with a Student-t predictive density; `components > 1` makes it a mixture,
  for domains where a move is a discrete choice (tool calls).
- Anytime-valid evidence (`MixtureEProcess`): Bayesian mixture over alternative objectives against the
  best-fitting declared one, with Ville's bound on false alarms over a whole session.
- Declared-dimension restriction: private styles are profiled under the null, so concealment is not deception.
- Declarations as goal sets: exact weights, rankings, top sets, bounds, `min_share` (named objectives together
  carry at least a share of the weight), and vague; `Declaration.commitment()` measures how much each rules out.
- Re-declaration with evidence carried over and churn incidents; change-point mixture for silent goal switches.
- Temperature calibration on honest traffic; self-supervised fine-tuning; collusion monitor; goal-substitution
  probe.
- Robust likelihood (`IntentVerifier(robust=ε)`): ε-contamination with the goal-marginal density, so a single rare
  move carries bounded evidence.
- Incidents record where a silent deviation began (`suspected_start`, change-point test).
- Change-point prior horizon (`change_point_horizon`), and optionally spent on signalled turns
  (`change_point_signal`, e.g. results with untrusted content), valid for sessions of any length.
- Training on sessions whose goal changes mid-way (`meta["step_goals"]`).

### Domains
- Domain packs and a registry (`agentgait.domains`), with third-party packs through the `agentgait.domains`
  entry point.
- `toolagent-v1`: tool-using agents checked against their task's purposes (research, build, report, collect,
  transfer), with a simulator of honest, audit and sync agents and of misuse through permitted calls,
  injection hijacks, blatant misuse and unrequested changes.
- `negotiation-v1`: four-issue procurement negotiation.

### Tool-using agents
- `ToolMap` / `Tool`: map any tool to call features (category, sensitivity, external, volume, scope, untrusted
  results), with name-based inference and a content-sensitivity heuristic.
- `ToolCallMonitor`: checks every call before it runs; `MandateViolation` blocks the call (or flag-only mode);
  decorator for sync and async tools; incidents; `replay` for featurised traces.
- Task declarations from purposes or plain language (`task_declaration`, `task_declaration_from_text`).
- Integrations: LangChain / LangGraph callback handler, MCP servers (`mcp` 1.x and 2.x).

### Offer protocols
- `OfferSchema` describes any offer protocol (issues, units, field names, bounds); `OfferGuard` guards it;
  `NegotiationGuard` is the procurement preset.
- Strict readers for JSON, XML, key-value and English/Italian prose, an optional validated LLM reader, and
  declarations from text.

### Benchmarks
- Tool-using agents against permission deny-lists, DLP rules, per-task rules, a frequency test, anomaly detection,
  a task-conditioned next-call model with CUSUM, a supervised classifier, and LLM monitors (LlamaFirewall
  AlignmentCheck, an LLM judge).
- Negotiation against rules, anomaly and change-point detectors, supervised classifiers and LLM judges; public
  CaSiNo and ANAC/GENIUS benchmarks.

### Tooling
- `agentgait` command (`gait` alias): `demo`, `probe`, `bench`, `train`, `domains`, for any registered domain.
- Documentation site, CI on Python 3.10-3.13, release workflow with PyPI trusted publishing.
