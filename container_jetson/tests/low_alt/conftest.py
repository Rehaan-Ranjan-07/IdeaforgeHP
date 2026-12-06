"""Test set-up for the low_alt MaDCoW tests. Version 1.1.0 (2026-12-04).

Puts <container_jetson>/code on sys.path (so `import low_alt` works), the vendored newprep folder after it (top-level
`tirpp`, as prep_v2._tirpp() does) and ../high_alt (the synthetic frames of test_madcow_np). No bytecode is written.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parent / "high_alt"))
sys.path.append(str(CODE / "low_alt" / "third_party" / "newprep"))
