# DECISIONS (where each thing came from)

1. The pipeline is split by altitude (`alt`, metres above take-off): low = alt < 1000, high = alt >= 1000. This document set covers the low-altitude pipeline only: our own Pipeline 1 (whitened X1 + CFOG + X3 + frozen R2na_x3). The high-altitude pipeline is separate and later. No reference-design half (too slow, ownership/licence unknown, its valid score does not exist).
2. Every frozen constant is in a constants file of the low-altitude pipeline; the answer rule is `frozen_R2na_x3.json` (byte-identical to the validated one).
3. The per-frame localizer reproduces the validated batch scripts step by step; verified frame by frame against the batch run (tests recorded in the experiment log).
4. Map preprocessing tiles the WHOLE map (whole-map mode); the batch evaluation shortcut that pruned tiles using the test frames is not used at run time.
5. No frame cache, no intermediate files: everything per frame stays in memory; `/tmp` is the only writable path while serving.
6. Weights: SAMF, Config A, DINOv2, Restormer (thermal), MINIMA-ELoFTR. Sources and licence status: `DECLARATIONS.md`.
7. Open items: licence closure, Jetson timing, whole-map preprocessing time and size, the updated kit (4 Dec).
