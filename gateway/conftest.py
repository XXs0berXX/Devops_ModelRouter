"""Test setup for the gateway.

`router/` and `backends/` live at the repo root. In the container the Dockerfile
copies them next to app/, so plain imports work. Running pytest from gateway/
they are one directory up, so add that to the path.

Unit tests always use the keyword router stub and the fake backends: no trained
model and no Ollama, Chroma or cloud key exist in CI, and a unit test should not
depend on any of them. Tests that want a failure force it themselves.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ROUTER_STUB", "1")
os.environ.setdefault("BACKENDS_FAKE", "1")
# No audit database unless a test sets one up (tests/test_audit.py does).
os.environ.pop("DATABASE_URL", None)
