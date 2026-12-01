"""Pytest configuration for the structure-training contract.

Makes the repository root importable so tests can run from anywhere via
``pytest training/tests``.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
