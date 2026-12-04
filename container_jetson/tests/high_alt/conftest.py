"""Puts <container_jetson>/code and this folder (for _synth) on sys.path; writes no bytecode into code/."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True                                   # no __pycache__ in container_jetson/code
HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "code"                                  # <container_jetson>/code (holds high_alt/)
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))                                    # _synth (synthetic test frames)
