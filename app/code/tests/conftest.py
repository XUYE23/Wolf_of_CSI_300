"""Global pytest configuration and shared fixtures."""

import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(CODE_ROOT))

os.environ.setdefault("BDC2026_TEST_MODE", "1")
