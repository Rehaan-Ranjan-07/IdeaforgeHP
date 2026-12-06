"""Config A retrieval embedder: DINOv2 ViT-B/14 + LoRA (rank 16, last 4 blocks, attn.qkv/attn.proj) + SALADHeadV2.

Trained by retrieval_finetune/train_config_ab.py. A drop-in for samf_embed.SamfEmbedder with the same
dim / queries() / tiles01() / tiles() interface.

queries() takes images already percentile-stretched by uav_query.stretch(); Config A was trained on
that preparation, so they are not stretched again. Satellite tiles are only converted to greyscale, resized and
normalised.
"""
import os

import numpy as np

MODEL_NAME = "dinov2_vitb14"
IMG_SIZE = 224
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LAST_N_BLOCKS = 4
LORA_TARGETS = [f"blocks.{b}.attn.{m}" for b in range(12 - LAST_N_BLOCKS, 12) for m in ("qkv", "proj")]
NUM_CLUSTERS = 64
CLUSTER_PROJ_DIM = 32
CLS_PROJ_DIM = 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

DEFAULT_CKPT = os.environ.get(
    "GEOLOC_CONFIGA_CKPT",
    "<set GEOLOC_CONFIGA_CKPT>",
)


def _build_lora_dinov2(device):
    """Return the DINOv2 backbone with LoRA adapters, loaded from the local torch hub folder."""
    import torch
    from peft import LoraConfig, get_peft_model

    # Load the repository cached in TORCH_HOME as a local folder. The "facebookresearch/dinov2:main" form queries
    # github.com (serve has no network) and writes TORCH_HOME/hub/trusted_list, which fails on the read-only
    # /data/models. The pretrained weights still come from TORCH_HOME/hub/checkpoints.
    repo = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if not os.path.isfile(os.path.join(repo, "hubconf.py")):
        raise FileNotFoundError(f"DINOv2 hub repo not found at {repo}; set TORCH_HOME to the folder holding hub/")
    base = torch.hub.load(repo, MODEL_NAME, source="local")
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      target_modules=LORA_TARGETS, bias="none")
    model = get_peft_model(base, cfg)
    return model.to(device)


def _build_head_module():
    """Return a new SALADHeadV2 aggregation head; the caller loads its weights."""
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
        def __init__(self, dim=768, num_clusters=NUM_CLUSTERS, cluster_proj_dim=CLUSTER_PROJ_DIM,
                     cls_proj_dim=CLS_PROJ_DIM, sinkhorn_iters=3, hidden_mult=1):
            super().__init__()
            self.num_clusters = num_clusters
            self.sinkhorn_iters = sinkhorn_iters
            self.cluster_score = _MLP(dim, dim * hidden_mult, num_clusters)
            self.feat_proj = _MLP(dim, dim * hidden_mult, cluster_proj_dim)
            self.cls_proj = _MLP(dim, dim * hidden_mult, cls_proj_dim)
            self.dustbin = nn.Parameter(torch.tensor(1.0))

        def forward(self, patch_tokens, cls_token):
            B, N, _ = patch_tokens.shape
            scores = self.cluster_score(patch_tokens)
            dustbin_col = self.dustbin.expand(B, N, 1)
            log_alpha = torch.cat([scores, dustbin_col], dim=-1)
            for _ in range(self.sinkhorn_iters):
                log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=2, keepdim=True)
                log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
            assign = log_alpha.exp()[:, :, :self.num_clusters]
            feat = self.feat_proj(patch_tokens)
            agg = torch.einsum("bnk,bnd->bkd", assign, feat)
            agg = F.normalize(agg, p=2, dim=-1)
            salad_out = agg.flatten(1)
            cls_out = F.normalize(self.cls_proj(cls_token), p=2, dim=-1)
            out = torch.cat([salad_out, cls_out], dim=-1)
            return F.normalize(out, p=2, dim=-1)

    return _SALADHeadV2()


class ConfigADinov2Embedder:
    """Config A embedder: L2-normalised descriptors of dim 64 x 32 + 256 = 2304."""

    dim = NUM_CLUSTERS * CLUSTER_PROJ_DIM + CLS_PROJ_DIM

    def __init__(self, models_dir=None, device=None, checkpoint_path=None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = _build_lora_dinov2(self.device)

        ckpt_path = checkpoint_path or DEFAULT_CKPT
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"ConfigADinov2Embedder needs a trained checkpoint; {ckpt_path} not found. "
                "Set GEOLOC_CONFIGA_CKPT or pass checkpoint_path=."
            )
        ckpt = torch.load(ckpt_path, map_location=self.device)
        missing, unexpected = self.backbone.load_state_dict(ckpt["enc_q_lora"], strict=False)
        assert not unexpected, f"unexpected keys loading LoRA weights: {unexpected}"

        self.head = _build_head_module().to(self.device)
        self.head.load_state_dict(ckpt["head"])
        self.head.eval()
        self.backbone.eval()
        for p in self.head.parameters():
            p.requires_grad = False
        for p in self.backbone.parameters():
            p.requires_grad = False

    def _run(self, greys, batch=int(os.environ.get("GEOLOC_CONFIGA_BATCH", 128))):
        """Embed float32 [0, 1] grey images in batches -> (n, dim)."""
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
                out_dict = self.backbone.forward_features(t)
                emb = self.head(out_dict["x_norm_patchtokens"], out_dict["x_norm_clstoken"])
                out.append(emb.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def queries(self, greys):
        """Embed float32 [0, 1] UAV images, already stretched by uav_query.stretch() -> (n, dim)."""
        return self._run(greys)

    def tiles01(self, greys):
        """Embed float32 [0, 1] grey tiles -> (n, dim)."""
        return self._run(greys)

    def tiles(self, rgbs):
        """Embed uint8 tiles, RGB (SAMF convention) or grey -> (n, dim)."""
        greys = [r if r.ndim == 2 else r.mean(-1) for r in rgbs]
        return self._run([g.astype(np.float32) / 255.0 for g in greys])
