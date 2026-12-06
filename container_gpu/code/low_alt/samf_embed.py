"""SAMF global descriptor: Swin-T + DSEM + MARM + NetVLAD, 8192-d, L2-normalised (third_party/samf).

Input preparation matches the training code (datasets_ws.py):
- thermal query: grey to 3 channels, PIL contrast x3, ImageNet normalisation, 256 x 256, modality 1 ("ir")
- satellite tile: 3 channels, ImageNet normalisation, 256 x 256, modality 0

torch is imported inside functions (see low_alt/__init__.py).
"""
import argparse
import os
import sys
import types

import numpy as np

from . import config

SAMF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "samf")
CKPT_NAME = "samf_best_model.pth"
SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IR, RGB = 1, 0


def _stub_training_imports():
    """Stub training-only packages imported by network.py that are not installed."""
    import importlib.util
    stubs = {
        "transformers": {"AutoModel": object, "ViTModel": object},
        "googledrivedownloader": {"download_file_from_google_drive": None},
        "faiss": {},
        "einops": {"rearrange": None},
        "einops.layers": {},
        "einops.layers.torch": {"Rearrange": object},
    }
    for name, attrs in stubs.items():
        root = name.split(".")[0]
        if root in sys.modules or importlib.util.find_spec(root) is not None:
            continue
        mod = sys.modules.setdefault(name, types.ModuleType(name))
        for k, v in attrs.items():
            setattr(mod, k, v)


def _fixed_args():
    """Fixed architecture options read from the vendored parser.py so they match the training code."""
    with open(os.path.join(SAMF_DIR, "parser.py"), encoding="utf-8") as fh:
        src = fh.read()
    block = src.split("# Fixed SAMF architecture options.")[1].split("return args")[0]
    a = argparse.Namespace(resize=[SIZE, SIZE])
    exec(block.replace("\n    ", "\n").replace("args.", "a."), {"a": a})
    a.pretrain = "none"          # The weights come from the checkpoint.
    return a


def _load_net(ckpt, device):
    """Return the vendored SAMF network with its checkpoint loaded (random weights with GEOLOC_DUMMY_WEIGHTS=1)."""
    import torch
    _stub_training_imports()
    if SAMF_DIR not in sys.path:
        sys.path.insert(0, SAMF_DIR)
    from model import network    # Vendored SAMF package.
    net = network.GeoLocalizationNet(_fixed_args())
    if dummy_weights():
        print(f"WARNING: GEOLOC_DUMMY_WEIGHTS=1 -- SAMF has RANDOM weights, {ckpt} not read. "
              "Pipeline smoke test only; every result is meaningless.", file=sys.stderr, flush=True)
        return net.eval().to(device)
    numpy_core_alias()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)   # Own checkpoint, so full unpickling is accepted.
    net.load_state_dict(ck["model_state_dict"], strict=True)
    return net.eval().to(device)


def dummy_weights():
    """Return True for the smoke test (GEOLOC_DUMMY_WEIGHTS=1): random weights, no checkpoint read."""
    return os.environ.get("GEOLOC_DUMMY_WEIGHTS") == "1"


def numpy_core_alias():
    """Alias numpy._core.* to numpy.core so a checkpoint pickled under numpy 2 loads on numpy 1.26. No-op on numpy 2."""
    if hasattr(np, "_core") or "numpy._core" in sys.modules:
        return
    import numpy.core as core
    sys.modules["numpy._core"] = core
    for sub in ("multiarray", "numeric", "_multiarray_umath", "umath", "fromnumeric"):
        if hasattr(core, sub):
            sys.modules[f"numpy._core.{sub}"] = getattr(core, sub)


def pil_contrast(rgb_u8, factor):
    """Apply PIL ImageEnhance.Contrast: a blend with the image's mean grey level."""
    if factor == 1:
        return rgb_u8
    grey = rgb_u8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    m = float(int(grey.mean() + 0.5))
    return np.clip(m + factor * (rgb_u8.astype(np.float32) - m), 0, 255).astype(np.uint8)


class SamfEmbedder:
    """SAMF embedder, loaded once before READY; holds only the network and no per-image state (SPEC section 6)."""

    dim = 8192

    def __init__(self, models_dir=None, device=None, contrast=3.0):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = _load_net(os.path.join(models_dir or config.MODELS, CKPT_NAME), self.device)
        self.contrast = contrast

    def _run(self, rgbs, modality, batch=int(os.environ.get("GEOLOC_SAMF_BATCH", 32))):
        # GEOLOC_SAMF_BATCH: images per forward pass; affects speed only (fp16 autocast, no batch-dependent layers).
        import cv2
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(rgbs), batch):
                x = np.stack([r if r.shape[:2] == (SIZE, SIZE)
                              else cv2.resize(r, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                              for r in rgbs[i:i + batch]])
                x = (x.astype(np.float32) / 255.0 - MEAN) / STD
                t = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(self.device)
                m = torch.full((len(t),), modality, dtype=torch.long, device=self.device)
                with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
                    e = self.net(t, modality=m)
                out.append(e.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)

    def queries(self, greys):
        """Embed float32 [0, 1] UAV images, 256 x 256 -> (n, 8192)."""
        rgbs = [pil_contrast(np.repeat((np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, -1),
                             self.contrast) for g in greys]
        return self._run(rgbs, IR)

    def tiles(self, rgbs):
        """Embed uint8 satellite tiles, grey or RGB -> (n, 8192)."""
        return self._run([r if r.ndim == 3 else np.repeat(r[..., None], 3, -1) for r in rgbs], RGB)

    def tiles01(self, greys):
        """Embed float32 [0, 1] grey tiles, 256 x 256 -> (n, 8192). No contrast boost: training applies it to thermal
        images only."""
        return self.tiles([(np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8) for g in greys])


# 2.0.0: SAMF-D1 (DINOv2-B/14 backbone, 252 px) replaces the paper's Swin SAMF when GEOLOC_SAMF_IMPL=d1 (F'').
# Same interface (.dim, .queries, .tiles, .tiles01). A replacement, not an addition: both networks use the Python package
# names `model` and `parser`, so only one can be imported in a process. The tile banks and whitening must be built with the
# same implementation (preprocess does, from the same setting).
if os.environ.get("GEOLOC_SAMF_IMPL") == "d1":
    D1_DIR = os.environ.get("GEOLOC_D1_DIR") or os.path.join(os.path.dirname(SAMF_DIR), "samf_d1")
    D1_CKPT = os.environ.get("GEOLOC_D1_CKPT") or os.path.join(config.MODELS, "samf_d1", "D1bestmodel.pth")
    if D1_DIR not in sys.path:
        sys.path.insert(0, D1_DIR)
    from samf_d1_embed import SamfD1Embedder as _D1

    class SamfEmbedder(_D1):                                       # noqa: F811  (deliberate replacement)
        def __init__(self, models_dir=None, device=None, contrast=3.0):
            super().__init__(ckpt=D1_CKPT, d1_dir=D1_DIR, device=device, contrast=contrast)
