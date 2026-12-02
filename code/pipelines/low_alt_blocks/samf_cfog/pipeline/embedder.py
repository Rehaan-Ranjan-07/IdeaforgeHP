"""SAMF-DINOv2 (D1) global descriptor: DINOv2-B/14 (252 px) + DSEM + MARM + NetVLAD -> 8192-d, L2-normalised.

The network is SAMF-work's own code (samf-dinov2 branch), built with its own parser so the architecture options
cannot drift from training. Input preprocessing matches its training (datasets_ws.py), as in A's samf_embed.py:
  thermal query : grey -> 3 channels, contrast x3 (PIL-style, about the mean grey), ImageNet norm, modality 1 (ir)
  satellite tile: grey -> 3 channels, ImageNet norm, modality 0 (rgb), no contrast boost
Both are resized to input_px x input_px if they are not already (prep gives them at the right size).

Only config.json is needed for DINOv2: the backbone is built empty from it and every weight comes from the D1
checkpoint (strict load). Runs on CUDA, DirectML (AMD/Intel on Windows) or CPU.
"""
from __future__ import annotations

import contextlib
import sys

import numpy as np

from .settings import PipeConfig, device_of

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IR, RGB = 1, 0


def pil_contrast(rgb_u8, factor):
    """PIL ImageEnhance.Contrast: blend with the image's mean grey level (same as A's samf_embed)."""
    if factor == 1:
        return rgb_u8
    grey = rgb_u8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    m = float(int(grey.mean() + 0.5))
    return np.clip(m + factor * (rgb_u8.astype(np.float32) - m), 0, 255).astype(np.uint8)


def _patch_autocast():
    """SAMF's forward wraps NetVLAD in torch.autocast(device_type=feat.device.type, enabled=False). DirectML's
    device type ('privateuseone') is not an autocast device; there the block just runs in full precision."""
    import torch
    if getattr(torch.autocast, "_samf_safe", False):
        return
    orig = torch.autocast

    def safe(device_type, *a, **k):
        if device_type in ("cuda", "cpu", "xpu", "mps"):
            return orig(device_type, *a, **k)
        return contextlib.nullcontext()
    safe._samf_safe = True
    torch.autocast = safe


ATTN_NEW_TO_OLD = {".attention.q_proj.": ".attention.attention.query.", ".attention.k_proj.": ".attention.attention.key.",
                   ".attention.v_proj.": ".attention.attention.value.", ".attention.o_proj.": ".attention.output.dense."}


def _rename_attention(sd, target):
    """D1 was saved with a newer transformers whose Dinov2 attention is q_proj/k_proj/v_proj/o_proj; older versions
    call the same (768, 768) weights attention.query/key/value + output.dense. Map whichever way the installed
    version needs; nothing else changes, and the load stays strict."""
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


def build_net(cfg: PipeConfig, device):
    import torch
    import transformers
    from pipelines.low_alt_blocks.samf_cfog.samf.parser import parse_arguments          # SAMF-work's parser (port: qualified import, nothing on sys.path)
    args = parse_arguments(["--datasets_folder", ".", "--backbone", "dinov2", "--dinov2_path", cfg.dinov2_config_dir,
                            "--resize", str(cfg.input_px), str(cfg.input_px), "--device", "cpu"])
    # DINOv2Backbone calls AutoModel.from_pretrained(folder): build from config.json alone instead
    orig = transformers.AutoModel.from_pretrained
    transformers.AutoModel.from_pretrained = staticmethod(
        lambda src, *a, **k: transformers.AutoModel.from_config(transformers.AutoConfig.from_pretrained(src)))
    try:
        from pipelines.low_alt_blocks.samf_cfog.samf.model import network
        net = network.GeoLocalizationNet(args)
    finally:
        transformers.AutoModel.from_pretrained = orig
    ck = torch.load(cfg.samf_ckpt, map_location="cpu", weights_only=False)     # our own checkpoint
    sd = _rename_attention(ck.get("model_state_dict", ck), net.state_dict())
    net.load_state_dict(sd, strict=True)
    info = dict(epoch=ck.get("epoch"), best_r5=ck.get("best_r5"), n_params=sum(p.numel() for p in net.parameters()),
                ckpt_keys=[k for k in ck.keys()] if isinstance(ck, dict) else None)
    net = net.eval()
    if cfg.half and device != "cpu":
        net = net.half()
    _patch_autocast()
    net = net.to(device)
    if not isinstance(device, str):
        # DirectML computes NetVLAD wrongly (every stage before it matches the CPU to 1e-6, NetVLAD's output does
        # not: cosine 0.125 to the CPU's, pipeline/debug_dml.py). NetVLAD is tiny (128 x 18 x 18 in), so it runs on
        # the CPU and everything before it stays on the GPU.
        net.aggregation = _OnCpu(net.aggregation.float().cpu())
        info["netvlad_on"] = "cpu"
    return net, info


class _OnCpu(__import__("torch").nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        return self.mod(x.float().cpu())


class SamfD1:
    dim = 8192

    @property
    def input_px(self):
        return self.cfg.input_px

    def __init__(self, cfg: PipeConfig = PipeConfig(), device=None):
        import torch
        torch.set_grad_enabled(False)
        self.cfg = cfg
        self.device = device if device is not None else device_of(cfg)
        self.net, self.info = build_net(cfg, self.device)
        self.dtype = torch.float16 if (cfg.half and self.device != "cpu") else torch.float32

    def _run(self, rgbs, modality):
        import cv2
        import torch
        n, out = self.cfg.input_px, []
        for i in range(0, len(rgbs), self.cfg.batch):
            x = np.stack([r if r.shape[:2] == (n, n) else cv2.resize(r, (n, n), interpolation=cv2.INTER_AREA)
                          for r in rgbs[i:i + self.cfg.batch]])
            x = (x.astype(np.float32) / 255.0 - MEAN) / STD
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(self.device, self.dtype)
            m = torch.full((len(t),), modality, dtype=torch.long).to(self.device)
            # CUDA: fp16 autocast, as in training (bf16 there) and in A's samf_embed; SAMF keeps NetVLAD in fp32
            with (torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else contextlib.nullcontext()):
                e = self.net(t, modality=m)
            out.append(e.float().cpu().numpy())
        e = np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)

    @staticmethod
    def _u8_3(g):
        return np.repeat((np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, -1)

    def queries(self, greys):
        """float32 [0, 1] UAV queries (prep output) -> (n, 8192)."""
        return self._run([pil_contrast(self._u8_3(g), self.cfg.contrast) for g in greys], IR)

    def tiles(self, greys):
        """float32 [0, 1] satellite tiles (prep.tiles output) -> (n, 8192). No contrast boost (thermal side only)."""
        return self._run([self._u8_3(g) for g in greys], RGB)

    def feature_maps(self, greys, tiles=False):
        """The patch features NetVLAD pools (after the backbone, DSEM, MARM and the conv layer): (n, C, 18, 18) float32
        tensors on the model's device, for thermal queries (tiles=False) or satellite tiles (tiles=True). Used by the
        patch-level retrieval test (pipeline.locate.patch_scores); the descriptor itself is computed as usual."""
        cap = []
        hook = self.net.aggregation.register_forward_pre_hook(lambda m, inp: cap.append(inp[0].detach().float()))
        try:
            if tiles:
                self.tiles(greys)
            else:
                self.queries(greys)
        finally:
            hook.remove()
        import torch
        return torch.cat(cap)
