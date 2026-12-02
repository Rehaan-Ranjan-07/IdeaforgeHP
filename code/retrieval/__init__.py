"""Retrieval embedders: SAMF (Swin-T + DSEM + MARM + NetVLAD, 8192-d), Config A (DINOv2 + LoRA + SALAD head, 2304-d) and PCA whitening.

Used by the low-altitude pipeline (alt < 1000 m). Nothing here may import a GPU library at module import time:
code/run must reach its READY line even when a heavy dependency is missing, so torch, cv2 and peft imports live inside the
functions that need them.
"""
