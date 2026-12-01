"""Frozen DINOv2 (ViT-B/14) + a NetVLAD head trained on Thermal-UAV-Paired (public data),
as a drop-in replacement for geoloc.samf_embed.SamfEmbedder / geoloc.dinov2_vlad_embed.Dinov2VladEmbedder.

Same dim/.queries()/.tiles01()/.tiles() interface, so every call site needs only its import
swapped -- done here via eval/run_with_netvlad.py's monkeypatch of get_embedder_cls(), not by
editing retrieval_model.py or any existing driver script.

Preprocessing matches Dinov2VladEmbedder exactly (single-channel grey, any size, cv2.INTER_AREA
resize to 224, replicate to 3ch, ImageNet normalise) so the head sees the same distribution at
real-pipeline inference time as it did during training (where satellite images were explicitly
grayscaled to match this -- see retrieval_finetune/train_netvlad_dinov2.py).

DINOv2 itself stays frozen throughout -- only the head was ever trained.
"""
import os

import numpy as np

MODEL_NAME = "dinov2_vitb14"
EMBED_DIM = 768
IMG_SIZE = 224
NUM_CLUSTERS = 64
PROJ_DIM = 128
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

DEFAULT_CKPT = os.environ.get(
    "GEOLOC_NETVLAD_CKPT",
    "<set GEOLOC_NETVLAD_CKPT>",
)


def _load_dinov2(device):
    import torch
    m = torch.hub.load("facebookresearch/dinov2", MODEL_NAME)
    return m.eval().to(device)


def _build_head_module():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Head(nn.Module):
        def __init__(self, dim=EMBED_DIM, proj_dim=PROJ_DIM, num_clusters=NUM_CLUSTERS):
            super().__init__()
            self.proj = nn.Linear(dim, proj_dim)
            self.assign = nn.Linear(dim, num_clusters)
            self.centroids = nn.Parameter(torch.randn(num_clusters, proj_dim) * 0.01)

        def forward(self, patch_tokens):
            soft_assign = F.softmax(self.assign(patch_tokens), dim=-1)
            proj_tokens = self.proj(patch_tokens)
            vlad = torch.einsum("bnk,bnd->bkd", soft_assign, proj_tokens)
            a_sum = soft_assign.sum(dim=1)
            vlad = vlad - a_sum.unsqueeze(-1) * self.centroids.unsqueeze(0)
            vlad = F.normalize(vlad, p=2, dim=-1)
            vlad = vlad.flatten(1)
            return F.normalize(vlad, p=2, dim=-1)

    return _Head()


class NetVLADDinov2Embedder:
    """Drop-in replacement for SamfEmbedder/Dinov2VladEmbedder. dim=8192 (64 clusters x 128)."""

    dim = NUM_CLUSTERS * PROJ_DIM  # 8192

    def __init__(self, models_dir=None, device=None, checkpoint_path=None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = _load_dinov2(self.device)

        ckpt = checkpoint_path or DEFAULT_CKPT
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"NetVLADDinov2Embedder needs a trained head checkpoint; {ckpt} not found. "
                "Set GEOLOC_NETVLAD_CKPT or pass checkpoint_path=."
            )
        self.head = _build_head_module().to(self.device)
        state = torch.load(ckpt, map_location=self.device)
        self.head.load_state_dict(state)
        self.head.eval()
        for p in self.head.parameters():
            p.requires_grad = False

    def _run(self, greys, batch=32):
        """float32 [0, 1] grey images, any size -> (n, dim). Processes and aggregates one
        batch at a time (not all patch tokens held at once) -- a full tile-pyramid level can be
        tens of thousands of tiles, which would otherwise be far too much GPU/CPU memory."""
        import cv2
        import torch

        if not greys:
            return np.zeros((0, self.dim), np.float32)

        out = []
        with torch.no_grad():
            for i in range(0, len(greys), batch):
                chunk = greys[i:i + batch]
                x = np.stack([cv2.resize(np.clip(g, 0, 1).astype(np.float32), (IMG_SIZE, IMG_SIZE),
                                          interpolation=cv2.INTER_AREA) for g in chunk])
                x = np.repeat(x[..., None], 3, -1)
                x = (x - MEAN) / STD
                t = torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32)).to(self.device)
                feats = self.backbone.forward_features(t)["x_norm_patchtokens"]
                emb = self.head(feats)
                out.append(emb.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def queries(self, greys):
        """float32 [0, 1] UAV images, any size -> (n, dim). No contrast boost (matches
        Dinov2VladEmbedder's convention, and the head was trained without one)."""
        return self._run(greys)

    def tiles01(self, greys):
        """float32 [0, 1] grey satellite tiles -> (n, dim)."""
        return self._run(greys)

    def tiles(self, rgbs):
        """uint8 or grey satellite tiles -> (n, dim). Accepts SAMF's uint8 convention too."""
        greys = [r if r.ndim == 2 else r.mean(-1) for r in rgbs]
        return self._run([g.astype(np.float32) / 255.0 for g in greys])
