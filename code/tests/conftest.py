import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the ppt package
sys.path.insert(0, str(Path(__file__).resolve().parent))       # _synth (synthetic test frames)
