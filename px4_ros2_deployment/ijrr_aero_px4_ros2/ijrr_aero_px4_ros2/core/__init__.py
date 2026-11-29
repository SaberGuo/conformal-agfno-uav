"""Core physics, ProbeFlow, AG-FNO, RS-ACI, and multi-step planner modules."""
from pathlib import Path
import sys

_CORE_DIR = str(Path(__file__).resolve().parent)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)
