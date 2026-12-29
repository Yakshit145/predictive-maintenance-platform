"""Sensor Exploration page entrypoint (delegates to shared view module)."""

# ruff: noqa: E402
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dashboard.app.auth_state import enforce_standalone_page_auth
from dashboard.app.components.styles import get_api_client
from dashboard.app.views import sensor_exploration

if enforce_standalone_page_auth(get_api_client()):
    sensor_exploration.render()
