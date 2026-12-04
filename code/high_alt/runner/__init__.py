"""Localisation of the high-altitude pipeline: precise window search (pipeline), whole-area search (area), tile vote
(tiles), refusal rule (reject), the one-call Locator (locate), FFT matching (matching/dense.py) and the serve adapter
(serve.py). Ported from code_v7_fast/code/ppt/search/ and ppt/matching/.

Version 7.0.0 (2026-12-04). Target: Python 3.10, torch 2.8.0, numpy 1.26.4, OpenCV 4.10.0.84, scipy 1.15.3.
"""
__version__ = "7.0.0"
