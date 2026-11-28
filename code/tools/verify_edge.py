"""Check that this code tree's CFOG matches the stand-alone reference (tools/cfog_reference.py) for both kernels.

    python tools/verify_edge.py            # (or: python tools/verify_edge.py <code tree root>)

Compares ppt.matching.dense.cfog (CPU) and ppt.search.area.cfog_torch (GPU, if CUDA is there) with cfog_reference.cfog
on a deterministic test image, at sigma_space 2.5 (precise checks) and 3.0 (pooled coarse features):
the default setting must be sobel3 = the RAW (base) CFOG, set_edge(ksize=5) must be sobel5, and the two must differ.
Prints PASS / FAIL.
"""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(1, str(Path(__file__).resolve().parent))
from cfog_reference import cfog as ref, test_image  # noqa: E402
from ppt.matching import dense  # noqa: E402

img, mask = test_image()
ok = True
print("code:", dense.__file__)
try:
    import torch
    from ppt.search.area import cfog_torch
    gpu = torch.cuda.is_available()
except ImportError:
    gpu = False


def check(variant, label):
    global ok
    for sp in (2.5, 3.0):
        want = ref(img, mask, variant=variant, sigma_space=sp)
        dc = float(np.abs(dense.cfog(img, mask, sigma_space=sp) - want).max())
        ok &= dc < 1e-5
        line = f"{label}, sigma_space {sp}: CPU diff {dc:.2e} {'ok' if dc < 1e-5 else 'FAIL'}"
        if gpu:
            dg = float(np.abs(cfog_torch(img, mask, sigma_space=sp) - want).max())
            ok &= dg < 1e-4
            line += f" | GPU diff {dg:.2e} {'ok' if dg < 1e-4 else 'FAIL'}"
        print(line)


dense.reset_edge()
print("default setting:", dense.EDGE, dense.edge_tag())
ok &= dense.edge_tag() == "sobel3"
check("base", "default (sobel3) vs reference base (RAW CFOG)")
dense.set_edge(ksize=5)
check("sobel5", "ksize 5 vs reference sobel5")
d = float(np.abs(ref(img, mask, variant="sobel5") - ref(img, mask, variant="base")).max())
print(f"sobel5 differs from base by {d:.3f} {'ok' if d > 1e-3 else 'FAIL'}")
ok &= d > 1e-3
dense.reset_edge()
if not gpu:
    print("GPU not checked (no CUDA)")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
