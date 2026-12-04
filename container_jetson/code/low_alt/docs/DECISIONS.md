# DECISIONS (where each thing came from)

1. Unified pipeline for all altitudes = our own Pipeline 1 alone (whitened X1 + CFOG + X3 + frozen R2na_x3). No altitude split, no reference-design half (too slow, ownership/licence unknown, its valid score does not exist).
2. Every frozen constant is in code/constants.json; the answer rule is code/rule/frozen_R2na_x3.json (byte-identical to the validated one).
3. Per-frame Localizer (code/geoloc/locate.py) reproduces the validated batch scripts step by step; verified frame by frame against the batch run (tests recorded in the experiment log).
4. Preprocessing tiles the WHOLE map (code/mapprep/q02_tiles.py --whole-map); the batch evaluation shortcut that pruned tiles using the test frames is not used at run time.
5. No frame cache, no intermediate files: everything per frame stays in memory; /tmp is the only writable path while serving.
6. Weights: SAMF, Config A, DINOv2, Restormer (thermal), MINIMA-ELoFTR. Sources and licence status: DECLARATIONS.md.
7. Open items: licence closure, Jetson timing, whole-map preprocessing time and size, the updated kit (4 Dec).
