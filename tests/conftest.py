"""Tests use the weights shipped in the package; tests/test_hub.py covers the Hugging Face path with a stub."""
import os

os.environ.setdefault("GAIT_WEIGHTS", "bundled")
