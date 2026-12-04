"""Test set-up for the high_alt pipeline tests (ported from code_v7_fast/code/tests/conftest.py).

Version 7.0.0 (2026-12-04). Puts <container_jetson>/code on sys.path (so `import high_alt` works) and this folder
(for _synth, the synthetic test frames). No bytecode is written, so a test run never writes into code/.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True                                   # no __pycache__ in container_jetson/code
HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "code"                                  # <container_jetson>/code (holds high_alt/)
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))                                    # _synth (synthetic test frames)
