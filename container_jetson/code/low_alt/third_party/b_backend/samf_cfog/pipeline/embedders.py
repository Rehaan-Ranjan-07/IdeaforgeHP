"""Embedders for the retrieval comparison. Every model has the same interface:

    emb.dim, emb.input_px, emb.device
    emb.queries(greys)  float32 [0, 1] grey UAV images (already stretched by prep) -> (n, dim) L2-normalised float32
    emb.tiles(greys)    float32 [0, 1] grey satellite tiles                       -> (n, dim) L2-normalised float32

  d1      SAMF-DINOv2 (pipeline.embedder.SamfD1): 252 px, 8192-d, contrast x3 on the thermal side, modality IR / RGB
  swin    SAMF with a Swin-T backbone (the team's `samf` branch, vendored in SAMF-swin/ under the package names
          swin_model / swin_parser so it cannot clash with the D1 branch): 256 px, 8192-d, same input conventions as D1
  configa DINOv2 ViT-B/14 + LoRA (r 16, last 4 blocks, qkv + proj) + SALAD head (64 x 32 + 256 = 2304-d): 224 px, ImageNet
          normalisation, queries are the stretched grey image as it is (no contrast boost), the same network for tiles

`make_embedder(pc)` picks by pc.embedder. The tile index of a model is built with pc.input_px = emb.input_px (pipeline.build_index
cuts the tiles at that size), so a model's index lives in its own folder.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import types
from pathlib import Path

import numpy as np

from .embedder import IR, MEAN, RGB, STD, SamfD1, pil_contrast
from .settings import PipeConfig, device_of

ROOT = Path(__file__).resolve().parents[1]
SWIN_DIR = ROOT / "SAMF-swin"
INPUT_PX = {"d1": 252, "swin": 256, "configa": 224}


def ckpt_of(pc: PipeConfig) -> str:
    return {"d1": pc.samf_ckpt, "swin": pc.swin_ckpt, "configa": pc.configa_ckpt}[pc.embedder]


def make_embedder(pc: PipeConfig, device=None):
    if pc.embedder == "d1":
        return SamfD1(pc, device)
    if pc.embedder == "swin":
        return SwinSamf(pc, device)
    if pc.embedder == "configa":
        return ConfigA(pc, device)
    raise ValueError(f"unknown embedder {pc.embedder!r} (d1 | swin | configa)")


# ------------------------------------------------------------------------------------------------------ SAMF-Swin
def _stub_training_imports():
    """network.py imports packages only training uses. Stub the ones that are not installed."""
    import importlib.util
    stubs = {"transformers": {"AutoModel": object, "ViTModel": object},
             "googledrivedownloader": {"download_file_from_google_drive": None},
             "faiss": {}, "einops": {"rearrange": None}, "einops.layers": {}, "einops.layers.torch": {"Rearrange": object}}
    for name, attrs in stubs.items():
        root = name.split(".")[0]
        if root in sys.modules or importlib.util.find_spec(root) is not None:
            continue
        mod = sys.modules.setdefault(name, types.ModuleType(name))
        for k, v in attrs.items():
            setattr(mod, k, v)


def _swin_args(size):
    """The paper's fixed architecture options, read from the vendored parser so they cannot drift from the training code."""
    src = (SWIN_DIR / "swin_parser.py").read_text(encoding="utf-8")
    block = src.split("# Fixed SAMF architecture options.")[1].split("return args")[0]
    a = argparse.Namespace(resize=[size, size])
    exec(block.replace("\n    ", "\n").replace("args.", "a."), {"a": a})
    a.pretrain = "none"                       # the weights come from the checkpoint
    return a


def _load_swin(ckpt, device, size=256):
    import torch
    _stub_training_imports()
    if str(SWIN_DIR) not in sys.path:
        sys.path.insert(0, str(SWIN_DIR))
    from swin_model import network            # the vendored Swin branch (renamed package, no clash with D1's `model`)
    net = network.GeoLocalizationNet(_swin_args(size))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_state_dict"], strict=True)
    info = dict(epoch=ck.get("epoch_num"), best_r5=ck.get("best_r5"), recalls=ck.get("recalls"))
    return net.eval().to(device), info


class SwinSamf:
    dim = 8192

    def __init__(self, pc: PipeConfig, device=None):
        import torch
        torch.set_grad_enabled(False)
        self.cfg = pc
        self.input_px = INPUT_PX["swin"]
        self.device = device if device is not None else device_of(pc)
        if not pc.swin_ckpt or not Path(pc.swin_ckpt).exists():
            raise FileNotFoundError(f"SAMF-Swin checkpoint not found: '{pc.swin_ckpt}' (swin_ckpt in the config)")
        self.net, self.info = _load_swin(pc.swin_ckpt, self.device, self.input_px)

    def _run(self, rgbs, modality):
        import cv2
        import torch
        n, out = self.input_px, []
        for i in range(0, len(rgbs), self.cfg.batch):
            x = np.stack([r if r.shape[:2] == (n, n) else cv2.resize(r, (n, n), interpolation=cv2.INTER_AREA)
                          for r in rgbs[i:i + self.cfg.batch]])
            x = (x.astype(np.float32) / 255.0 - MEAN) / STD
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(self.device)
            m = torch.full((len(t),), modality, dtype=torch.long).to(self.device)
            with (torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else contextlib.nullcontext()):
                e = self.net(t, modality=m)
            out.append(e.float().cpu().numpy())
        e = np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)

    @staticmethod
    def _u8_3(g):
        return np.repeat((np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, -1)

    def queries(self, greys):
        return self._run([pil_contrast(self._u8_3(g), self.cfg.contrast) for g in greys], IR)

    def tiles(self, greys):
        return self._run([self._u8_3(g) for g in greys], RGB)


# ------------------------------------------------------------------------------------------------------ Config A
NUM_CLUSTERS, CLUSTER_PROJ_DIM, CLS_PROJ_DIM = 64, 32, 256
LORA_R, LORA_ALPHA, LORA_DROPOUT, LAST_N_BLOCKS = 16, 32, 0.05, 4


def _build_lora_dinov2(device):
    import torch
    from peft import LoraConfig, get_peft_model
    # low_alt 3.0.1: the repo cached in TORCH_HOME, loaded as a local folder (as low_alt/configa_dinov2_embed.py). The
    # "facebookresearch/dinov2" form opens https://github.com/facebookresearch/dinov2/tree/main/ (torch.hub._parse_repo_info) on every
    # load and writes TORCH_HOME/hub/trusted_list; no network is allowed. The pretrained weights come from TORCH_HOME/hub/checkpoints.
    repo = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if not os.path.isfile(os.path.join(repo, "hubconf.py")):
        raise FileNotFoundError(f"DINOv2 hub repo not found at {repo}; set TORCH_HOME to the folder holding hub/")
    base = torch.hub.load(repo, "dinov2_vitb14", source="local")
    targets = [f"blocks.{b}.attn.{m}" for b in range(12 - LAST_N_BLOCKS, 12) for m in ("qkv", "proj")]
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=targets, bias="none")
    return get_peft_model(base, cfg).to(device)


def _build_head():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _MLP(nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))

        def forward(self, x):
            return self.net(x)

    class _SALADHeadV2(nn.Module):
        def __init__(self, dim=768, num_clusters=NUM_CLUSTERS, cluster_proj_dim=CLUSTER_PROJ_DIM, cls_proj_dim=CLS_PROJ_DIM,
                     sinkhorn_iters=3, hidden_mult=1):
            super().__init__()
            self.num_clusters, self.sinkhorn_iters = num_clusters, sinkhorn_iters
            self.cluster_score = _MLP(dim, dim * hidden_mult, num_clusters)
            self.feat_proj = _MLP(dim, dim * hidden_mult, cluster_proj_dim)
            self.cls_proj = _MLP(dim, dim * hidden_mult, cls_proj_dim)
            self.dustbin = nn.Parameter(torch.tensor(1.0))

        def forward(self, patch_tokens, cls_token):
            B, N, _ = patch_tokens.shape
            scores = self.cluster_score(patch_tokens)
            log_alpha = torch.cat([scores, self.dustbin.expand(B, N, 1)], dim=-1)
            for _ in range(self.sinkhorn_iters):
                log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=2, keepdim=True)
                log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
            assign = log_alpha.exp()[:, :, :self.num_clusters]
            feat = self.feat_proj(patch_tokens)
            agg = F.normalize(torch.einsum("bnk,bnd->bkd", assign, feat), p=2, dim=-1)
            cls_out = F.normalize(self.cls_proj(cls_token), p=2, dim=-1)
            return F.normalize(torch.cat([agg.flatten(1), cls_out], dim=-1), p=2, dim=-1)

    return _SALADHeadV2()


class ConfigA:
    dim = NUM_CLUSTERS * CLUSTER_PROJ_DIM + CLS_PROJ_DIM          # 2304

    def __init__(self, pc: PipeConfig, device=None):
        import torch
        torch.set_grad_enabled(False)
        self.cfg = pc
        self.input_px = INPUT_PX["configa"]
        self.device = device if device is not None else device_of(pc)
        if not pc.configa_ckpt or not Path(pc.configa_ckpt).exists():
            raise FileNotFoundError(f"Config A checkpoint not found: '{pc.configa_ckpt}' (configa_ckpt in the config)")
        self.backbone = _build_lora_dinov2(self.device)
        ck = torch.load(pc.configa_ckpt, map_location=self.device, weights_only=False)     # a torch file, whatever its extension
        missing, unexpected = self.backbone.load_state_dict(ck["enc_q_lora"], strict=False)
        assert not unexpected, f"unexpected keys loading the LoRA weights: {unexpected}"
        self.head = _build_head().to(self.device)
        self.head.load_state_dict(ck["head"])
        self.backbone.eval()
        self.head.eval()
        for p in list(self.head.parameters()) + list(self.backbone.parameters()):
            p.requires_grad = False
        self.info = dict(lora_keys=len(ck["enc_q_lora"]), head_keys=len(ck["head"]), missing_non_lora=len(missing))

    def _run(self, greys):
        import cv2
        import torch
        n, out = self.input_px, []
        with torch.no_grad():
            for i in range(0, len(greys), self.cfg.batch):
                x = np.stack([cv2.resize(np.clip(g, 0, 1).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
                              for g in greys[i:i + self.cfg.batch]])
                x = (np.repeat(x[..., None], 3, -1) - MEAN) / STD
                t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)).astype(np.float32)).to(self.device)
                with (torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else contextlib.nullcontext()):
                    d = self.backbone.forward_features(t)
                    e = self.head(d["x_norm_patchtokens"], d["x_norm_clstoken"])
                out.append(e.float().cpu().numpy())
        e = np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)

    def queries(self, greys):
        return self._run(list(greys))

    def tiles(self, greys):
        return self._run(list(greys))


# ------------------------------------------------------------------------------------------------------ check
def main():
    """python -m pipeline.embedders --config cfg.json [--embedder swin]: load the model, embed a few random images and a few real
    ones if --images is given; prints dim, norms, time per image. Run it before building an index."""
    import time
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--embedder")
    a = ap.parse_args()
    pc = PipeConfig.load(a.config, **({"embedder": a.embedder} if a.embedder else {}))
    pc = PipeConfig.load(a.config, embedder=pc.embedder, input_px=INPUT_PX[pc.embedder])
    t0 = time.time()
    emb = make_embedder(pc)
    print(f"{pc.embedder}: loaded in {time.time() - t0:.1f} s on {emb.device}; dim {emb.dim}, input {emb.input_px} px, info {getattr(emb, 'info', None)}")
    rng = np.random.default_rng(0)
    g = [np.clip(rng.normal(0.5, 0.2, (emb.input_px, emb.input_px)).astype(np.float32), 0, 1) for _ in range(16)]
    for what, fn in (("queries", emb.queries), ("tiles", emb.tiles)):
        fn(g[:2])
        t = time.time()
        e = fn(g)
        dt = time.time() - t
        assert e.shape == (16, emb.dim) and np.isfinite(e).all(), e.shape
        print(f"  {what}: {e.shape}, norm {np.linalg.norm(e, axis=1).mean():.3f}, {1000 * dt / 16:.1f} ms per image")
    print("OK")


if __name__ == "__main__":
    main()
