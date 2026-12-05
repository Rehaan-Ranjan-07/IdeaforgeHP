"""SAMF-D1 embedder (DINOv2-B/14 + DSEM + MARM + NetVLAD, 8192-d, 252 px), a drop-in for samf_embed.SamfEmbedder (low_alt 1.3.0).

Ported from the 4 Dec 2026 low-altitude bundle (d1_embedder/samf_d1_embed.py); the network code is vendored in third_party/samf_d1/
(the package's SAMF-work, verbatim). The paths come from retriever.py (no E:\\ folders); everything else is the bundle's code.

Same interface as SamfEmbedder: `.dim`, `.queries(greys float [0,1])`, `.tiles(rgbs uint8)`, `.tiles01(greys float [0,1])`, `.net`.
It is a REPLACEMENT for the paper's SAMF, not an addition: the D1 network code uses the python package names `model` and `parser`,
the same names as the Swin SAMF vendored in third_party/samf, so both cannot be imported in one process. samf_embed.py rebinds
`SamfEmbedder` to this class when retriever.impl() == "d1".

Preprocessing is the package's (pipeline/embedder.py): thermal query = grey x3 channels + PIL contrast x3 + ImageNet norm, modality 1;
tile = grey x3 + ImageNet norm, modality 0, no contrast; images resized (INTER_AREA) to 252 if not already. Weights: strict load.
Env: GEOLOC_D1_CKPT (checkpoint), GEOLOC_D1_DIR (folder with samf_dinov2/ and dinov2-base/), GEOLOC_SAMF_BATCH,
GEOLOC_DUMMY_WEIGHTS=1 (random weights, smoke test only, as for SAMF).
"""
import contextlib
import os
import sys

import numpy as np

from . import retriever

SIZE = 252
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IR, RGB = 1, 0
ATTN_NEW_TO_OLD = {".attention.q_proj.": ".attention.attention.query.", ".attention.k_proj.": ".attention.attention.key.",
                   ".attention.v_proj.": ".attention.attention.value.", ".attention.o_proj.": ".attention.output.dense."}


def pil_contrast(rgb_u8, factor):
    if factor == 1:
        return rgb_u8
    grey = rgb_u8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    m = float(int(grey.mean() + 0.5))
    return np.clip(m + factor * (rgb_u8.astype(np.float32) - m), 0, 255).astype(np.uint8)


def _rename_attention(sd, target):
    """Whichever attention naming the installed transformers uses; nothing else changes and the load stays strict."""
    if all(k in target for k in sd):
        return sd
    out = {}
    for k, v in sd.items():
        for new, old in ATTN_NEW_TO_OLD.items():
            if new in k and k.replace(new, old) in target:
                k = k.replace(new, old)
            elif old in k and k.replace(old, new) in target:
                k = k.replace(old, new)
        out[k] = v
    return out


def _stub_training_imports():
    """network.py imports packages only training uses (as geoloc.samf_embed does): stub the missing ones."""
    import importlib.util
    import types
    for name, attrs in {"googledrivedownloader": {"download_file_from_google_drive": None}, "faiss": {}}.items():
        if name in sys.modules or importlib.util.find_spec(name) is not None:
            continue
        mod = sys.modules.setdefault(name, types.ModuleType(name))
        for k, v in attrs.items():
            setattr(mod, k, v)


def _load_net(ckpt, d1_dir, device):
    import torch
    import transformers
    _stub_training_imports()
    src = os.path.join(d1_dir, "samf_dinov2")
    if src not in sys.path:
        sys.path.insert(0, src)
    from parser import parse_arguments                     # the D1 branch's own parser (its folder is first on sys.path)
    args = parse_arguments(["--datasets_folder", ".", "--backbone", "dinov2", "--dinov2_path", os.path.join(d1_dir, "dinov2-base"),
                            "--resize", str(SIZE), str(SIZE), "--device", "cpu"])
    orig = transformers.AutoModel.from_pretrained          # build the backbone empty from config.json; every weight comes from the checkpoint
    transformers.AutoModel.from_pretrained = staticmethod(
        lambda s, *a, **k: transformers.AutoModel.from_config(transformers.AutoConfig.from_pretrained(s)))
    try:
        from model import network
        net = network.GeoLocalizationNet(args)
    finally:
        transformers.AutoModel.from_pretrained = orig
    from .samf_embed import dummy_weights
    if dummy_weights():
        print(f"WARNING: GEOLOC_DUMMY_WEIGHTS=1 -- SAMF-D1 has RANDOM weights, {ckpt} not read. "
              "Pipeline smoke test only; every result is meaningless.", file=sys.stderr, flush=True)
        return net.eval().to(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(_rename_attention(ck.get("model_state_dict", ck), net.state_dict()), strict=True)
    return net.eval().to(device)


class SamfD1Embedder:
    dim = 8192

    def __init__(self, ckpt=None, d1_dir=None, device=None, contrast=3.0):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.contrast = contrast
        self.net = _load_net(ckpt or retriever.d1_ckpt(), d1_dir or retriever.d1_dir(), self.device)

    def _run(self, rgbs, modality, batch=int(os.environ.get("GEOLOC_SAMF_BATCH", 32))):
        import cv2
        import torch
        with torch.inference_mode():          # was a process-wide torch.set_grad_enabled(False) in the bundle; same numbers
            return self._embed(rgbs, modality, batch, cv2, torch)

    def _embed(self, rgbs, modality, batch, cv2, torch):
        out = []
        for i in range(0, len(rgbs), batch):
            x = np.stack([r if r.shape[:2] == (SIZE, SIZE) else cv2.resize(r, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                          for r in rgbs[i:i + batch]])
            x = (x.astype(np.float32) / 255.0 - MEAN) / STD
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(self.device)
            m = torch.full((len(t),), modality, dtype=torch.long, device=self.device)
            with (torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else contextlib.nullcontext()):
                e = self.net(t, modality=m)
            out.append(e.float().cpu().numpy())
        e = np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)

    @staticmethod
    def _u8_3(g):
        return np.repeat((np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, -1)

    def queries(self, greys):
        return self._run([pil_contrast(self._u8_3(g), self.contrast) for g in greys], IR)

    def tiles(self, rgbs):
        return self._run([r if r.ndim == 3 else np.repeat(r[..., None], 3, -1) for r in rgbs], RGB)

    def tiles01(self, greys):
        return self.tiles([(np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8) for g in greys])
