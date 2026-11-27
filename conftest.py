"""Ensure the repository root is importable as the `src` package during tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
