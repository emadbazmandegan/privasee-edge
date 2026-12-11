from __future__ import annotations

import sys
from pathlib import Path

ORCHESTRATION_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ORCHESTRATION_ROOT.parent
if str(ORCHESTRATION_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATION_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
