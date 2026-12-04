"""Task-Aware Downscaling (TAD/TAU) — reimplemented from:
Kim, Choi, Lim, Lee. "Task-Aware Image Downscaling", ECCV 2018.

No official code exists; this follows Sec. 3.2 of the paper exactly:
  encoder g: downscaling layer (reverse sub-pixel conv) -> 3 residual blocks
             with a global (feature-space, EDSR-style) residual connection
             -> output conv to the image channels
  decoder f: mirror of the encoder, with the sub-pixel upscaling layer at the end
  compression module: differentiable quantization of the TAD image to 8-bit
    (per the paper, inserted only for the final fine-tuning iterations)
  loss (Eq. 4, lives in train.py):
    L1(f(g(I)), I) + lambda * L1(g(I), bicubic_downscale(I))

All convs are 3x3 with 64 feature channels ("fixed channel size of 64"); the
sub-pixel layers go 64 -> 256 -> shuffle -> 64 (and the reverse), as stated in
the paper. Residual blocks are two convs + one ReLU, no batch norm (as EDSR).

Adapted for single-channel (IR/thermal) images: in_channels=1.
Scale factors are powers of 2 — the paper handles larger factors (up to x128)
by applying the x2 scaling recursively; here that is one stage per power of 2.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Two 3x3 convs with one ReLU, no batch norm — same as EDSR."""

    def __init__(self, n_feats: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class Body(nn.Module):
    """3 residual blocks + conv, wrapped by the global residual connection."""

    def __init__(self, n_feats: int, n_blocks: int = 3):
        super().__init__()
        self.blocks = nn.Sequential(
            *[ResBlock(n_feats) for _ in range(n_blocks)],
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )

    def forward(self, x):
        return x + self.blocks(x)


class DownStage(nn.Module):
    """One x2 encoder stage: downscaling layer first, then the body.

    Downscaling layer = reverse sub-pixel conv: conv raises the image to
    n_feats/4 channels, pixel-unshuffle aligns 2x2 blocks into channels,
    giving n_feats channels at half resolution.
    """

    def __init__(self, channels: int, n_feats: int = 64, n_blocks: int = 3,
                 guide_skip: bool = True):
        super().__init__()
        assert n_feats % 4 == 0
        self.down = nn.Sequential(
            nn.Conv2d(channels, n_feats // 4, 3, padding=1),
            nn.PixelUnshuffle(2),
        )
        self.body = Body(n_feats, n_blocks)
        self.tail = nn.Conv2d(n_feats, channels, 3, padding=1)
        # Fig. 2 of the paper: the guide image (bicubic-downscaled input) is ADDED
        # pixel-wise to the network output, so g learns only the residual to it.
        # Adds no parameters; must match how the checkpoint was trained.
        self.guide_skip = guide_skip

    def forward(self, x):
        out = self.tail(self.body(self.down(x)))
        if self.guide_skip:
            out = out + F.interpolate(x, scale_factor=0.5, mode="bicubic",
                                      align_corners=False, antialias=True)
        return out


class UpStage(nn.Module):
    """One x2 decoder stage: body first, upscaling layer at the end.

    Upscaling layer = sub-pixel conv: conv 64 -> 256, pixel-shuffle back to
    64 channels at double resolution, then the output conv to image channels.
    """

    def __init__(self, channels: int, n_feats: int = 64, n_blocks: int = 3):
        super().__init__()
        self.head = nn.Conv2d(channels, n_feats, 3, padding=1)
        self.body = Body(n_feats, n_blocks)
        self.up = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * 4, 3, padding=1),
            nn.PixelShuffle(2),
        )
        self.tail = nn.Conv2d(n_feats, channels, 3, padding=1)

    def forward(self, x):
        return self.tail(self.up(self.body(self.head(x))))


class Quantize(nn.Module):
    """Compression module: differentiable quantization (paper: 8-bit uint8).

    Straight-through estimator: rounding in forward, identity in backward.
    Per the paper, keep it OFF for most of training and insert it only for
    the final few hundred fine-tuning iterations.

    bits=16 stores the TAD image as 16-bit grayscale PNG instead — useful for
    16-bit IR sources where the LR should keep the full bit depth.
    """

    def __init__(self, bits: int = 8):
        super().__init__()
        self.levels = float(2 ** bits - 1)

    def forward(self, x):
        x = x.clamp(0, 1)
        q = torch.round(x * self.levels) / self.levels
        return x + (q - x).detach()


class TAD(nn.Module):
    def __init__(self, scale: int = 2, in_channels: int = 1,
                 n_feats: int = 64, n_blocks: int = 3, quantize: bool = False,
                 guide_skip: bool = True):
        super().__init__()
        assert scale >= 2 and (scale & (scale - 1)) == 0, "scale must be a power of 2"
        self.scale = scale
        n_stages = int(math.log2(scale))
        self.encoder = nn.Sequential(
            *[DownStage(in_channels, n_feats, n_blocks, guide_skip) for _ in range(n_stages)])
        self.decoder = nn.Sequential(
            *[UpStage(in_channels, n_feats, n_blocks) for _ in range(n_stages)])
        self.quant = Quantize() if quantize else nn.Identity()

    def enable_quantization(self, bits: int = 8):
        self.quant = Quantize(bits)

    def downscale(self, hr):
        return self.quant(self.encoder(hr))

    def upscale(self, tad):
        return self.decoder(tad)

    def forward(self, hr):
        tad = self.downscale(hr)   # I_TAD — the image you store/transmit
        tau = self.upscale(tad)    # I_TAU — the reconstruction
        return tad, tau
