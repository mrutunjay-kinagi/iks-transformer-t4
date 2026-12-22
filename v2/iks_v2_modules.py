"""Compatibility shim: canonical module lives at src/iks_v2/iks_v2_modules.py."""
import os
import sys

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from iks_v2.iks_v2_modules import *  # noqa: F401, F403, E402
