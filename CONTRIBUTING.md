# Contributing

Issues and pull requests are welcome. Security problems go through private reporting instead: see
[SECURITY.md](SECURITY.md).

## Set up

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,integrations,docs]"
pytest && ruff check src tests examples scripts
mkdocs serve                          # docs at http://127.0.0.1:8000
```

* The notebook is generated: edit `scripts/make_notebook.py`, then run it.
* The bundled checkpoints are reproducible: `python scripts/build_pretrained.py --domain negotiation-v1` (about 20
  minutes on a CPU) and `--domain toolagent-v1` (see the script's docstring for the exact settings).
* Benchmarks: `scripts/run_toolagent.py`, `scripts/run_benchmark.py`, `scripts/run_anac.py`,
  `scripts/run_casino.py`, `scripts/run_protocol_experiments.py`.

## What a change needs

* **Statistics** (`evidence.py`, `calibrate.py`, `verifier.Hypotheses`, `schema.Declaration.allows`): a test that
  shows the false-alarm bound still holds (see `tests/test_evidence.py`).
* **Readers and tool mapping** (`adapters.py`, `toolagent.py`): a test with the input that motivated it. Readers
  refuse what they cannot read unambiguously; keep it that way.
* **Benchmark results**: the script that produces them, and every baseline run at the same false-alarm budget.
  Report what does not favour GAIT too.
* A line in `CHANGELOG.md` under *Unreleased*.

## Most wanted

* **Domain packs** for new protocols: a `GoalSpace`, a simulator or honest traces, a trained checkpoint, shipped
  through the `agentgait.domains` entry point (claims settlement, ad bidding, RFQ execution, customer-service
  agents...). See the [guide](https://comidan.github.io/agent-gait/custom-domains/).
* **Real honest traces** of tool-using agents (with their tasks) to fine-tune and calibrate `toolagent-v1` beyond
  the simulator.
* **Integrations**: OpenAI Agents SDK, CrewAI, AutoGen, Semantic Kernel, A2A servers, watsonx Orchestrate.
* **New baselines** for the benchmarks: subclass `agentgait.benchmark.Detector`. LLM-monitor results on a GPU are
  especially welcome.
* **Adaptive adversaries**: agents that know the world model and try to mimic declared conduct.

## Releasing (maintainers)

Bump `__version__` in `src/agentgait/__init__.py`, move *Unreleased* to a version in `CHANGELOG.md`, and push a tag
`vX.Y.Z`. The release workflow checks the tag against the version, builds, publishes to PyPI through trusted
publishing and creates the GitHub release with the changelog notes.
