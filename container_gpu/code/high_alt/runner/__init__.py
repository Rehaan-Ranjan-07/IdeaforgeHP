"""High-altitude localisation: search, matching, refusal and the serve adapter.

Modules: window search (pipeline.py), whole-area search (area.py), tile vote (tiles.py), refusal (reject.py),
Locator (locate.py), FFT matching (matching/dense.py), serve adapter (serve.py) and the confidence of an answer
(confidence.py, 7.3.0; used by serve only with its `confidence` setting, off by default).

Target: Python 3.10, torch 2.8.0, numpy 1.26.4, OpenCV 4.10.0.84, scipy 1.15.3.
"""
__version__ = "7.4.1"
