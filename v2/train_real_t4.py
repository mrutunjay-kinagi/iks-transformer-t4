"""Compatibility shim: canonical script lives at scripts/train_real_t4.py."""
import os
import runpy
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_ROOT, "src", "iks_v2"), os.path.join(_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if __name__ == "__main__":
    runpy.run_path(os.path.join(_ROOT, "scripts", "train_real_t4.py"), run_name="__main__")
