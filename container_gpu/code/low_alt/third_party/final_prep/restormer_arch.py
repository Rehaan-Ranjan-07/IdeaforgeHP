"""Restormer (Zamir et al., CVPR 2022; official architecture, MIT licence) - 1-channel thermal version."""
import json, os
import torch, torch.nn as nn, torch.nn.functional as F

STAGES = ("encoder_level1", "encoder_level2", "encoder_level3", "latent",
          "decoder_level3", "decoder_level2", "decoder_level1", "refinement")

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
    def __init__(self, dim, factor, bias, hid=None):
        super().__init__()
        hid = int(dim * factor) if hid is None else int(hid)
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
    def __init__(self, dim, heads, factor, bias, ln, hid=None):
        super().__init__()
        self.norm1 = LayerNorm2d(dim, ln); self.attn = MDTA(dim, heads, bias)
        self.norm2 = LayerNorm2d(dim, ln); self.ffn = GDFN(dim, factor, bias, hid)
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
                 factor=2.66, bias=False, ln="BiasFree", hid=None):
        super().__init__()
        nb = dict(encoder_level1=num_blocks[0], encoder_level2=num_blocks[1], encoder_level3=num_blocks[2], latent=num_blocks[3],
                  decoder_level3=num_blocks[2], decoder_level2=num_blocks[1], decoder_level1=num_blocks[0], refinement=refinement)
        hid = dict(hid or {})                                # pruned model: {"stage.i": hidden width of that block's GDFN}
        valid = {f"{s}.{i}" for s in nb for i in range(nb[s])}
        if set(hid) - valid:
            raise ValueError(f"hid names blocks that do not exist: {sorted(set(hid) - valid)[:5]}")
        B = lambda st, n, d, h: nn.Sequential(*[TransformerBlock(d, h, factor, bias, ln, hid.get(f"{st}.{i}")) for i in range(n)])
        self.patch_embed = OverlapPatchEmbed(inp, dim, bias)
        self.encoder_level1 = B("encoder_level1", num_blocks[0], dim, heads[0]);              self.down1_2 = Downsample(dim)
        self.encoder_level2 = B("encoder_level2", num_blocks[1], dim * 2, heads[1]);          self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = B("encoder_level3", num_blocks[2], dim * 4, heads[2]);          self.down3_4 = Downsample(dim * 4)
        self.latent = B("latent", num_blocks[3], dim * 8, heads[3])
        self.up4_3 = Upsample(dim * 8); self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = B("decoder_level3", num_blocks[2], dim * 4, heads[2])
        self.up3_2 = Upsample(dim * 4); self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = B("decoder_level2", num_blocks[1], dim * 2, heads[1])
        self.up2_1 = Upsample(dim * 2)                                       # no 1x1 reduction at level 1 (paper)
        self.decoder_level1 = B("decoder_level1", num_blocks[0], dim * 2, heads[0])
        self.refinement = B("refinement", refinement, dim * 2, heads[0])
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


def slice_state_dict(sd, keep):
    """keep = {"stage.i": [kept hidden neuron indices]}. Neuron i = project_in/dwconv rows i and hid+i + project_out column i."""
    out = dict(sd)
    for blk, K in keep.items():
        p = blk + ".ffn."
        hid = sd[p + "project_out.weight"].shape[1]
        K = torch.as_tensor(sorted(K), dtype=torch.long, device=sd[p + "project_out.weight"].device)
        rows = torch.cat([K, K + hid])                      # same K for both halves: the gate multiplies x1_i * x2_i
        out[p + "project_in.weight"] = sd[p + "project_in.weight"].index_select(0, rows).clone()
        out[p + "dwconv.weight"] = sd[p + "dwconv.weight"].index_select(0, rows).clone()
        out[p + "project_out.weight"] = sd[p + "project_out.weight"].index_select(1, K).clone()
    return out


def load_restormer(ckpt_path, weights_only=False):
    """Original or pruned checkpoint, strict load. The widths of a pruned model (hid = {"stage.i": hidden width}) come from
    ck["hid"] inside the .pth, else from "hid" in <ckpt>.json next to it; with neither, the original widths."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=weights_only)
    hid = ck.get("hid") if isinstance(ck, dict) else None
    cfg = os.path.splitext(ckpt_path)[0] + ".json"
    if hid is None and os.path.exists(cfg):
        with open(cfg) as f:
            hid = json.load(f).get("hid")
    net = Restormer(1, 1, hid=hid)
    net.load_state_dict(ck.get("params", ck))
    return net.eval()
