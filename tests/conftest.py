"""pytest setup: make code/ and tests/ importable the way the container does (code/ is the import root)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
