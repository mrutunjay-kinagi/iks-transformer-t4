"""Compatibility shim: canonical module lives at src/iks_v2/predict_demo.py."""
import os
import sys

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from iks_v2.predict_demo import *  # noqa: F401, F403, E402

if __name__ == "__main__":
    main()
