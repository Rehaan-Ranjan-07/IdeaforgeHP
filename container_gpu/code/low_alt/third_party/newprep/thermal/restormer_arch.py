"""Restormer (Zamir et al., CVPR 2022; official architecture, MIT licence) - 1-channel thermal version."""
import torch, torch.nn as nn, torch.nn.functional as F

class LayerNorm2d(nn.Module):
    """Official Restormer LayerNorm over channels ('BiasFree' or 'WithBias'), statistics in fp32."""
    def __init__(self, dim, kind="BiasFree"):
        super().__init__()
        self.body = nn.Module(); self.kind = kind
        self.body.weight = nn.Parameter(torch.ones(dim))
        if kind != "BiasFree": self.body.bias = nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        dt = x.dtype; x = x.float()
        mu = x.mean(1, keepdim=True); var = x.var(1, keepdim=True, unbiased=False)
        w = self.body.weight.view(1, -1, 1, 1).float()
        y = (x / torch.sqrt(var + 1e-5) * w) if self.kind == "BiasFree" else \
            ((x - mu) / torch.sqrt(var + 1e-5) * w + self.body.bias.view(1, -1, 1, 1).float())
        return y.to(dt)

class GDFN(nn.Module):                                   # gated-Dconv feed-forward network (Eq. 2)
    def __init__(self, dim, factor, bias):
        super().__init__()
        hid = int(dim * factor)
        self.project_in = nn.Conv2d(dim, hid * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hid * 2, hid * 2, 3, padding=1, groups=hid * 2, bias=bias)
        self.project_out = nn.Conv2d(hid, dim, 1, bias=bias)
    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)

class MDTA(nn.Module):                                   # multi-Dconv head transposed attention (Eq. 1)
    def __init__(self, dim, heads, bias):
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q, k, v = (t.reshape(b, self.heads, c // self.heads, h * w) for t in (q, k, v))
        q = F.normalize(q.float(), dim=-1); k = F.normalize(k.float(), dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature.float()).softmax(dim=-1)   # C x C map, fp32
        out = (attn.to(v.dtype) @ v).reshape(b, c, h, w)
        return self.project_out(out)

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, factor, bias, ln):
        super().__init__()
        self.norm1 = LayerNorm2d(dim, ln); self.attn = MDTA(dim, heads, bias)
        self.norm2 = LayerNorm2d(dim, ln); self.ffn = GDFN(dim, factor, bias)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))

class OverlapPatchEmbed(nn.Module):
    def __init__(self, cin, dim, bias):
        super().__init__(); self.proj = nn.Conv2d(cin, dim, 3, padding=1, bias=bias)
    def forward(self, x): return self.proj(x)

class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__(); self.body = nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1, bias=False), nn.PixelUnshuffle(2))
    def forward(self, x): return self.body(x)

class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__(); self.body = nn.Sequential(nn.Conv2d(c, c * 2, 3, padding=1, bias=False), nn.PixelShuffle(2))
    def forward(self, x): return self.body(x)

class Restormer(nn.Module):
    def __init__(self, inp=1, out=1, dim=48, num_blocks=(4, 6, 6, 8), refinement=4, heads=(1, 2, 4, 8),
                 factor=2.66, bias=False, ln="BiasFree"):
        super().__init__()
        B = lambda n, d, h: nn.Sequential(*[TransformerBlock(d, h, factor, bias, ln) for _ in range(n)])
        self.patch_embed = OverlapPatchEmbed(inp, dim, bias)
        self.encoder_level1 = B(num_blocks[0], dim, heads[0]);              self.down1_2 = Downsample(dim)
        self.encoder_level2 = B(num_blocks[1], dim * 2, heads[1]);          self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = B(num_blocks[2], dim * 4, heads[2]);          self.down3_4 = Downsample(dim * 4)
        self.latent = B(num_blocks[3], dim * 8, heads[3])
        self.up4_3 = Upsample(dim * 8); self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = B(num_blocks[2], dim * 4, heads[2])
        self.up3_2 = Upsample(dim * 4); self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = B(num_blocks[1], dim * 2, heads[1])
        self.up2_1 = Upsample(dim * 2)                                       # no 1x1 reduction at level 1 (paper)
        self.decoder_level1 = B(num_blocks[0], dim * 2, heads[0])
        self.refinement = B(refinement, dim * 2, heads[0])
        self.output = nn.Conv2d(dim * 2, out, 3, padding=1, bias=bias)
    def forward(self, img):
        h, w = img.shape[-2:]
        x = F.pad(img, (0, (-w) % 8, 0, (-h) % 8), mode="reflect") if (h % 8 or w % 8) else img
        e1 = self.encoder_level1(self.patch_embed(x))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        lat = self.latent(self.down3_4(e3))
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        out = self.output(self.refinement(d1)) + x                           # global residual: I + R
        return out[..., :h, :w]
