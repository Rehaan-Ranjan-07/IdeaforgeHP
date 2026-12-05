"""SAMF-D1 loads from the vendored code and embeds (low_alt 1.3.0). Run inside the Jetson image (or any image with torch,
transformers, timm); random weights, so only shapes, the interface and the switch are checked, not accuracy.

    python3 d1_smoke.py            # exit code 0 and "D1 SMOKE OK" at the end
"""
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2] / "code"


def child(impl):
    env = dict(os.environ, GEOLOC_DATA_ROOT="/nonexistent", GEOLOC_DUMMY_WEIGHTS="1", PYTHONPATH=str(CODE), PYTHONDONTWRITEBYTECODE="1")
    env.pop("GEOLOC_SAMF_IMPL", None)
    if impl:
        env["GEOLOC_SAMF_IMPL"] = impl
    code = r'''
import sys, time
import numpy as np
from low_alt import retriever
from low_alt.samf_embed import SamfEmbedder
t = time.time()
e = SamfEmbedder()
load_s = time.time() - t
rs = np.random.RandomState(0)
q = e.queries([rs.rand(256, 256).astype("float32") for _ in range(3)])
tl = e.tiles01([rs.rand(256, 256).astype("float32") for _ in range(2)])
print(retriever.impl(), type(e).__mro__[1].__name__, SamfEmbedder.dim, q.shape, tl.shape, "loaded %.1fs" % load_s,
      "norms", float(np.linalg.norm(q, axis=1).min()), float(np.linalg.norm(q, axis=1).max()),
      "swin-samf-imported" if "model.network" in sys.modules and "samf_d1" not in sys.modules["model.network"].__file__ else "")
assert q.shape == (3, 8192) and tl.shape == (2, 8192), (q.shape, tl.shape)
'''
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    print((r.stdout.strip() or r.stderr.strip()[-900:]))
    return r.returncode, r.stdout


rc0, out0 = child(None)          # default: the paper's SAMF, unchanged
rc1, out1 = child("d1")          # SAMF-D1 from third_party/samf_d1
assert rc0 == 0 and out0.startswith("samf "), "default retriever must stay SAMF"
assert rc1 == 0 and out1.startswith("d1 "), "d1 retriever must load and embed"
print("D1 SMOKE OK")
