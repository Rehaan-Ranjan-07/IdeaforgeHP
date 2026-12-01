"""Map preparation for the low-altitude pipeline (alt < 500 m): shrunk map copies, tile banks (SAMF and Config A), PCA whitening.

Run the scripts as modules from code/ (python -m map_prep.q02_tiles); code/preprocess does that. paths.py holds the shared paths and map
helpers. A high-altitude map preparation will sit next to these files, so the file names here belong to the low-altitude one.
"""
