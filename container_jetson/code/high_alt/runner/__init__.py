"""High-altitude localisation: window search (pipeline), whole-area search (area), tile vote (tiles), refusal
(reject), Locator (locate), FFT matching (matching/dense.py), serve adapter (serve.py), confidence of an answer
(confidence.py, 7.3.0; used by serve only with its `confidence` setting, off by default).

Target: Python 3.10, torch 2.8.0, numpy 1.26.4, OpenCV 4.10.0.84, scipy 1.15.3.
"""
__version__ = "7.4.0"
