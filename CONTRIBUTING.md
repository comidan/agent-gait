# Contributing

Issues and PRs welcome. The bar for a change to the statistics (`evidence.py`, `calibrate.py`,
`verifier.Hypotheses`) is a test that shows the false-alarm bound still holds (see `tests/test_evidence.py`).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,notebook]"
pytest && ruff check src tests
python scripts/make_notebook.py        # the notebook is generated from this script
python scripts/build_pretrained.py     # reproduces assets/negotiation-v1.pt (~10 min, CPU)
```

Most wanted:
- **Domain packs**: a `GoalSpace` + featuriser + simulator for a new protocol (RFQ execution, claims settlement, ad bidding).
- **Text front-end**: a frozen sentence encoder feeding the JEPA encoder, for free-form A2A dialogue.
- **New baselines** for the benchmark: subclass `agentgait.benchmark.Detector` (an LLM judge result on a GPU is especially welcome).
- **Adaptive adversaries**: agents that know the world model and try to mimic declared dynamics.
- **Adapters** for A2A servers, MCP tool handlers, LangGraph / CrewAI / watsonx Orchestrate.
