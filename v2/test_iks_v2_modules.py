"""Compatibility shim: canonical test suite now lives at scripts/test_iks_v2_modules.py."""
import os
import runpy
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src", "iks_v2")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

if __name__ == "__main__":
    runpy.run_path(os.path.join(_ROOT, "scripts", "test_iks_v2_modules.py"), run_name="__main__")
