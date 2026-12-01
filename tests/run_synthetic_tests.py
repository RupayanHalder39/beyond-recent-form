"""Runs the leakage and integrity tests against SYNTHETIC inputs, so they work without licensed data.

The one test that compares with first-stage outputs is skipped. Usage: python tests/run_synthetic_tests.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))
from make_synthetic_data import make  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    make(Path(tmp))
    env = {**os.environ, "BRF_PROCESSED": tmp, "PYTHONDONTWRITEBYTECODE": "1"}
    suite = ROOT / "experiments/prospective_validation/tests/test_leakage.py"
    sys.exit(subprocess.run([sys.executable, str(suite)], env=env).returncode)
