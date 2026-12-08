## What this changes

## How it was checked

- [ ] `pytest` and `ruff check src tests` pass
- [ ] A change to the statistics (`evidence.py`, `calibrate.py`, `verifier.py`) comes with a test showing the false-alarm bound still holds
- [ ] New public functions have docstrings; user-visible changes are in `CHANGELOG.md`
