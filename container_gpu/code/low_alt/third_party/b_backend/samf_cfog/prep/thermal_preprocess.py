#!/usr/bin/env python3
"""
thermal_preprocess.py  -  complete thermal preprocessing (single file, self-contained)

  raw noisy 16-bit LWIR frame
    1. day/night detection            (p99-p1 range < 760 counts -> night)
    2. devignetting                   (learned lens-shading map x blind amplitude fit)
    3. destriping                     (column/row offsets from flat pixels only)
    4. Restormer + LoRA (merged)      (per-frame 0.5-99.5 % affine in, same affine out)
    5. normalisation                  (robust 1-99 % percentile stretch -> full 16-bit range)
    6. contrast enhancement           (CLAHE clip 2.0, 8x8 tiles; 16-bit)
    7. 8-bit matcher image            (+ optional brightness-flipped polarity version)

Steps 1-4 are IDENTICAL to training / thermal_prep.py (raw sensor grid, before PPT flattening).
Steps 5-7 reproduce the matcher preparation from PIPELINE.md s.3.5 (1-99 % stretch -> CLAHE -> normal + flipped).

Usage
-----
  python thermal_preprocess.py --input noisy_images.zip --weights restormer_thermal_merged.pth --out results
  python thermal_preprocess.py --input noisy_folder/   --weights restormer_thermal_merged.pth --out results --tta --flip
  python thermal_preprocess.py --input noisy.zip --weights w.pth --clean clean_folder_or_zip   # adds PSNR/SSIM
  python thermal_preprocess.py --input noisy.zip --no-restormer                                # sensor prep + contrast only

Outputs (in --out)
  restored16/   denoised frame, uint16 raw counts           -> feed to PPT flattening (keep full 16-bit)
  norm16/       percentile-normalised, full 16-bit range    -> viewing / any 16-bit consumer
  enhanced8/    stretch + CLAHE, uint8                      -> LoFTR / MatchAnything / CFOG input (after PPT)
  enhanced8_flip/ (with --flip) brightness-inverted enhanced8
  report.csv    per frame: day/night, noise before/after, range, stripe level, (PSNR/SSIM if --clean)
  preview.png   first frames: raw | restored | enhanced

Import in your pipeline
-----------------------
  from thermal_preprocess import ThermalPreprocessor
  pp = ThermalPreprocessor("restormer_thermal_merged.pth")        # once
  o = pp(img16)                                                   # every frame
  o["restored16"]  float32 counts (> 0)      o["norm01"]  float32 [0,1]
  o["enhanced8"]   uint8 CLAHE               o["enhanced8_flip"]  uint8 inverted

Recommended order in the localisation pipeline:  raw -> steps 1-4 -> PPT flatten (restored16)
-> on the FLATTENED image apply normalise + CLAHE (enhance_u8) -> matcher.
Requires: numpy, opencv-python, scipy (+ torch for Restormer; pandas/scikit-image optional for report/metrics).
"""
import argparse, io, json, re, sys, time, warnings, zipfile
from pathlib import Path
warnings.filterwarnings("ignore", message="All-NaN slice")
import numpy as np
import cv2
from scipy import ndimage

H0, W0 = 256, 320
IMG_EXT = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")

# --------------------------------------------------------------------------------------
# Learned camera vignetting (from boson320_noise_model.npz, embedded -> no extra file)
# --------------------------------------------------------------------------------------
V_DAY_COEF = [-0.2672, 11.894, 103.3785, -123.7363, 42.8017, 13.3075, -20.3388, -21.5051, 37.8165, 89.3059,
              14.561, -290.8921, -9.2376, 110.0109, -4.1757]
V_NIGHT_COEF = [0.1374, -25.7349, 283.6669, -383.4546, 125.8342, -10.1781, -142.1442, 11.2328, 135.0472, 31.1852,
                28.2665, -93.0028, -20.7603, 65.1678, -0.3334]


def _vignette_maps():
    yy, xx = np.mgrid[:H0, :W0].astype(np.float64)
    u, v = (xx - (W0 - 1) / 2) / (W0 / 2), (yy - (H0 - 1) / 2) / (W0 / 2)
    r2, th = u * u + v * v, np.arctan2(v, u)
    B = np.stack([np.ones_like(r2), r2, r2 ** 2, r2 ** 3, r2 ** 4, u, v, r2 * u, r2 * v, r2 * np.cos(2 * th),
                  r2 * np.sin(2 * th), r2 ** 2 * np.cos(2 * th), r2 ** 2 * np.sin(2 * th),
                  r2 ** 2 * np.cos(4 * th), r2 ** 2 * np.sin(4 * th)], -1)
    out = {}
    for k, c in (("day", V_DAY_COEF), ("night", V_NIGHT_COEF)):
        V = B @ np.array(c)
        V -= V[112:144, 140:180].mean()
        out[k] = V.astype(np.float32)
    return out


# --------------------------------------------------------------------------------------
# Restormer (official 1-channel bias-free architecture) - built lazily so torch is optional
# --------------------------------------------------------------------------------------
def build_restormer():
    import torch, torch.nn as nn, torch.nn.functional as F

    class LayerNorm2d(nn.Module):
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

    class GDFN(nn.Module):
        def __init__(self, dim, factor, bias):
            super().__init__()
            hid = int(dim * factor)
            self.project_in = nn.Conv2d(dim, hid * 2, 1, bias=bias)
            self.dwconv = nn.Conv2d(hid * 2, hid * 2, 3, padding=1, groups=hid * 2, bias=bias)
            self.project_out = nn.Conv2d(hid, dim, 1, bias=bias)

        def forward(self, x):
            x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
            return self.project_out(F.gelu(x1) * x2)

    class MDTA(nn.Module):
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
            attn = ((q @ k.transpose(-2, -1)) * self.temperature.float()).softmax(dim=-1)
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
            self.encoder_level1 = B(num_blocks[0], dim, heads[0]);      self.down1_2 = Downsample(dim)
            self.encoder_level2 = B(num_blocks[1], dim * 2, heads[1]);  self.down2_3 = Downsample(dim * 2)
            self.encoder_level3 = B(num_blocks[2], dim * 4, heads[2]);  self.down3_4 = Downsample(dim * 4)
            self.latent = B(num_blocks[3], dim * 8, heads[3])
            self.up4_3 = Upsample(dim * 8); self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
            self.decoder_level3 = B(num_blocks[2], dim * 4, heads[2])
            self.up3_2 = Upsample(dim * 4); self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
            self.decoder_level2 = B(num_blocks[1], dim * 2, heads[1])
            self.up2_1 = Upsample(dim * 2)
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
            return (self.output(self.refinement(d1)) + x)[..., :h, :w]

    return Restormer(1, 1)


# --------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------
def _patches(img, d=8, s=2):
    return np.lib.stride_tricks.sliding_window_view(img, (d, d))[::s, ::s].reshape(-1, d * d)


def flat_sigma(img, ff=0.1):
    """Blind noise estimate (counts) from the flattest 10 % of patches (PCA eigenvalue method)."""
    img = np.asarray(img, np.float64); P = _patches(img); g = ndimage.gaussian_filter(img, 1.5)
    sc = _patches(np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))).mean(1)
    P = P[np.argsort(sc)[: max(int(len(sc) * ff), 256)]]
    P = P - P.mean(0, keepdims=True)
    e = np.sort(np.linalg.eigvalsh(P.T @ P / len(P)))[::-1].clip(min=0)
    for i in range(len(e)):
        t = e[i:]; tau = t.mean()
        if (t > tau).sum() >= (t < tau).sum(): return float(np.sqrt(tau))
    return float(np.sqrt(e[-1]))


def stripe_level(x):
    """Std (counts) of column and row offsets on flat pixels: a measure of residual stripes."""
    x = x.astype(np.float32); hp = x - cv2.GaussianBlur(x, (0, 0), 2.0)
    g = cv2.GaussianBlur(x, (0, 0), 1.5); gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    hpm = np.where(gm > np.percentile(gm, 60), np.nan, hp)
    return float(np.nanstd(np.nanmedian(hpm, axis=0))), float(np.nanstd(np.nanmedian(hpm, axis=1)))


def psnr_ssim(img, ref):
    from skimage.metrics import peak_signal_noise_ratio as sp, structural_similarity as ss
    img = np.asarray(img, np.float64); ref = np.asarray(ref, np.float64)
    lo, hi = float(ref.min()), float(ref.max()); r = max(hi - lo, 1e-6)
    a, b = np.clip((img - lo) / r, 0, 1), (ref - lo) / r
    return float(sp(b, a, data_range=1.0)), float(ss(b, a, data_range=1.0))


# --------------------------------------------------------------------------------------
# Contrast / normalisation helpers (usable on any image, e.g. the PPT-flattened one)
# --------------------------------------------------------------------------------------
def normalise01(x, lo_p=1.0, hi_p=99.0, valid=None):
    """Robust percentile stretch -> float32 [0,1]. `valid` = optional bool mask (e.g. PPT footprint)."""
    x = np.asarray(x, np.float32)
    v = x[valid] if valid is not None and valid.any() else x
    lo, hi = np.percentile(v, [lo_p, hi_p])
    return np.clip((x - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def clahe16(x01, clip=2.0, tiles=8):
    """CLAHE on a float [0,1] image at 16-bit precision -> uint16."""
    u16 = np.clip(np.round(x01 * 65535), 0, 65535).astype(np.uint16)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(u16)


def enhance_u8(x, clip=2.0, tiles=8, lo_p=1.0, hi_p=99.0, valid=None):
    """Matcher input (PIPELINE.md 3.5): 1-99 % stretch -> 8-bit -> CLAHE(2.0, 8x8). Returns uint8."""
    u8 = np.clip(np.round(normalise01(x, lo_p, hi_p, valid) * 255), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(u8)


# --------------------------------------------------------------------------------------
# The preprocessor
# --------------------------------------------------------------------------------------
class ThermalPreprocessor:
    def __init__(self, restormer_ckpt=None, device=None, night_range_thr=760.0, devignette=True, destripe=True,
                 tta=False, fp16=False, clahe_clip=2.0, clahe_tiles=8, lo_p=1.0, hi_p=99.0):
        self.V = _vignette_maps()
        self.thr, self.do_vig, self.do_str, self.tta, self.fp16 = night_range_thr, devignette, destripe, tta, fp16
        self.clip, self.tiles, self.lo_p, self.hi_p = clahe_clip, clahe_tiles, lo_p, hi_p
        self.net = None; self.dev = "cpu"
        if restormer_ckpt:
            import torch
            self.torch = torch
            self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            ck = torch.load(restormer_ckpt, map_location="cpu", weights_only=False)
            sd = ck.get("params", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
            sd = {re.sub(r"^(module\.|net_g\.)+", "", k): v for k, v in sd.items()}
            self.net = build_restormer()
            self.net.load_state_dict(sd, strict=True)
            self.net = self.net.to(self.dev).eval()

    # ---- 1. day / night --------------------------------------------------------------
    def day_night(self, x):
        p1, p99 = np.percentile(x, [1, 99]); return "night" if self.thr > (p99 - p1) else "day"

    # ---- 2. devignette ---------------------------------------------------------------
    def devignette(self, x, dn):
        V = self.V[dn]
        if V.shape != x.shape: V = cv2.resize(V, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
        lp = cv2.GaussianBlur(x, (0, 0), 24); h, w = x.shape
        lp = lp - lp[h // 2 - 16:h // 2 + 16, w // 2 - 20:w // 2 + 20].mean()
        m = np.abs(V) > 40
        amp = float(np.clip(np.sum(lp[m] * V[m]) / max(float(np.sum(V[m] ** 2)), 1e-9), 0, 2.5))
        return x - amp * V

    # ---- 3. destripe -----------------------------------------------------------------
    @staticmethod
    def destripe(x):
        hp = x - cv2.GaussianBlur(x, (0, 0), 2.0)
        g = cv2.GaussianBlur(x, (0, 0), 1.5); gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        hpm = np.where(gm > np.percentile(gm, 60), np.nan, hp)
        col = np.nan_to_num(np.nanmedian(hpm, axis=0)); row = np.nan_to_num(np.nanmedian(hpm, axis=1))
        col -= cv2.GaussianBlur(col[None], (0, 0), 4)[0]; row -= cv2.GaussianBlur(row[None], (0, 0), 4)[0]
        return x - col[None, :] - row[:, None]

    # ---- 4. Restormer ----------------------------------------------------------------
    def _run(self, a, lo, sc):
        t = self.torch.from_numpy(np.ascontiguousarray((a - lo) / sc, dtype=np.float32))[None, None].to(self.dev)
        with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.float16,
                                                       enabled=self.fp16 and self.dev == "cuda"):
            return self.net(t)[0, 0].float().cpu().numpy()

    def restore(self, x):
        lo, hi = np.percentile(x, [0.5, 99.5]); sc = max(float(hi - lo), 1.0)
        if not self.tta:
            out = self._run(x, lo, sc)
        else:                                               # x8 self-ensemble
            out = np.zeros(x.shape, np.float64)
            for rot in range(4):
                for flip in (False, True):
                    a = np.rot90(x[:, ::-1] if flip else x, rot)
                    o = np.rot90(self._run(a, lo, sc), -rot); out += o[:, ::-1] if flip else o
            out /= 8
        return (out * sc + lo).astype(np.float32)

    # ---- everything ------------------------------------------------------------------
    def __call__(self, img):
        raw = np.asarray(img)
        if raw.ndim == 3: raw = raw[..., 0] if raw.shape[2] == 1 else raw[..., :3].mean(-1)
        is8 = raw.dtype == np.uint8
        x = raw.astype(np.float32) * (257.0 if is8 else 1.0)           # 8-bit input -> pseudo 16-bit counts
        dn = self.day_night(x)
        n_raw = flat_sigma(x)
        if self.do_vig and not is8: x = self.devignette(x, dn)        # vignetting map is in real sensor counts
        if self.do_str: x = self.destripe(x)
        sensor = x
        if self.net is not None: x = self.restore(x)
        restored = np.clip(x, 1.0, 65535.0).astype(np.float32)         # counts, > 0 (0 = "empty" in the PPT pipeline)
        n01 = normalise01(restored, self.lo_p, self.hi_p)
        e16 = clahe16(n01, self.clip, self.tiles)
        e8 = enhance_u8(restored, self.clip, self.tiles, self.lo_p, self.hi_p)
        info = dict(day_night=dn, noise_raw=n_raw, noise_out=flat_sigma(restored),
                    p1_p99_range=float(np.subtract(*np.percentile(restored, [99, 1]))),
                    stripe_col_raw=stripe_level(raw.astype(np.float32) * (257.0 if is8 else 1.0))[0],
                    stripe_col_out=stripe_level(restored)[0], input_8bit=is8)
        return dict(restored16=restored, sensor_prep=sensor, norm01=n01,
                    norm16=np.clip(np.round(n01 * 65535), 0, 65535).astype(np.uint16),
                    enhanced16=e16, enhanced8=e8, enhanced8_flip=255 - e8, info=info)


# --------------------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------------------
def iter_images(src):
    """Yield (name, ndarray) from a zip, a folder, or a single file; sorted, macOS junk skipped."""
    src = Path(src)
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(IMG_EXT)
                           and "__MACOSX" not in n and not Path(n).name.startswith("."))
            for n in names:
                a = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_UNCHANGED)
                if a is not None: yield n, a
    elif src.is_dir():
        for p in sorted(q for q in src.rglob("*") if q.suffix.lower() in IMG_EXT and not q.name.startswith(".")):
            a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if a is not None: yield str(p.relative_to(src)), a
    elif src.is_file():
        a = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if a is not None: yield src.name, a
    else:
        sys.exit(f"input not found: {src}")


def stem_png(name):
    return Path(name).with_suffix(".png").as_posix().replace("/", "__")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="zip / folder / single image of noisy frames")
    ap.add_argument("--weights", default=None, help="restormer_thermal_merged.pth")
    ap.add_argument("--no-restormer", action="store_true", help="skip denoising (sensor prep + contrast only)")
    ap.add_argument("--out", default="preprocessed")
    ap.add_argument("--clean", default=None, help="optional zip/folder of clean frames with the same file names -> PSNR/SSIM")
    ap.add_argument("--tta", action="store_true", help="x8 self-ensemble (8x slower, ~+0.1-0.3 dB)")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--flip", action="store_true", help="also write brightness-flipped enhanced8_flip/")
    ap.add_argument("--no-devignette", action="store_true"); ap.add_argument("--no-destripe", action="store_true")
    ap.add_argument("--clip", type=float, default=2.0, help="CLAHE clip limit"); ap.add_argument("--tiles", type=int, default=8)
    ap.add_argument("--device", default=None); ap.add_argument("--limit", type=int, default=0, help="process only first N frames")
    ap.add_argument("--preview", type=int, default=6, help="frames in preview.png (0 = none)")
    a = ap.parse_args()

    if not a.no_restormer and not a.weights:
        sys.exit("give --weights restormer_thermal_merged.pth  (or --no-restormer)")
    pp = ThermalPreprocessor(None if a.no_restormer else a.weights, a.device, devignette=not a.no_devignette,
                             destripe=not a.no_destripe, tta=a.tta, fp16=a.fp16, clahe_clip=a.clip, clahe_tiles=a.tiles)
    out = Path(a.out)
    dirs = {k: out / k for k in ("restored16", "norm16", "enhanced8") + (("enhanced8_flip",) if a.flip else ())}
    for d in dirs.values(): d.mkdir(parents=True, exist_ok=True)

    clean = {}
    if a.clean:
        for n, c in iter_images(a.clean): clean[Path(n).stem] = c.astype(np.float64)
        print(f"clean references: {len(clean)}")

    rows, prev, t0, n_odd = [], [], time.time(), 0
    for i, (name, img) in enumerate(iter_images(a.input)):
        if a.limit and i >= a.limit: break
        if img.shape[:2] != (H0, W0): n_odd += 1
        o = pp(img); fn = stem_png(name)
        cv2.imwrite(str(dirs["restored16"] / fn), np.round(o["restored16"]).astype(np.uint16))
        cv2.imwrite(str(dirs["norm16"] / fn), o["norm16"])
        cv2.imwrite(str(dirs["enhanced8"] / fn), o["enhanced8"])
        if a.flip: cv2.imwrite(str(dirs["enhanced8_flip"] / fn), o["enhanced8_flip"])
        r = dict(file=name, shape=f"{img.shape[1]}x{img.shape[0]}", **o["info"])
        ref = clean.get(Path(name).stem)
        if ref is not None and ref.shape == o["restored16"].shape:
            raw16 = img.astype(np.float64) * (257.0 if img.dtype == np.uint8 else 1.0)
            r["psnr_raw"], r["ssim_raw"] = psnr_ssim(raw16, ref)
            r["psnr_out"], r["ssim_out"] = psnr_ssim(o["restored16"], ref)
        rows.append(r)
        if len(prev) < a.preview: prev.append((name, img.astype(np.float32), o))
        if (i + 1) % 50 == 0: print(f"  {i + 1} frames | {(time.time() - t0) / (i + 1) * 1000:.0f} ms/frame")

    if not rows: sys.exit("no images found in the input")
    import pandas as pd
    R = pd.DataFrame(rows); R.to_csv(out / "report.csv", index=False)
    print(f"\n{len(R)} frames in {time.time() - t0:.1f} s -> {out.resolve()}")
    if n_odd: print(f"note: {n_odd} frame(s) are not {W0}x{H0}; the vignetting map was resized for them")
    print("day/night:", R.day_night.value_counts().to_dict())
    print(f"noise (counts, median): raw {R.noise_raw.median():.2f} -> out {R.noise_out.median():.2f} | "
          f"column stripes: {R.stripe_col_raw.median():.2f} -> {R.stripe_col_out.median():.2f}")
    if "psnr_out" in R:
        print(f"PSNR raw {R.psnr_raw.mean():.2f} -> out {R.psnr_out.mean():.2f} dB | "
              f"SSIM raw {R.ssim_raw.mean():.4f} -> out {R.ssim_out.mean():.4f}")

    if a.preview and prev:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(prev), 3, figsize=(11, 2.8 * len(prev))); axs = np.atleast_2d(axs)
        st = lambda z: np.clip((z - np.percentile(z, 1)) / max(np.percentile(z, 99) - np.percentile(z, 1), 1e-6), 0, 1)
        for k, (n, raw, o) in enumerate(prev):
            for c, (im, t) in enumerate([(raw, "raw (own stretch)"), (o["restored16"], "restored"), (o["enhanced8"], "stretch + CLAHE")]):
                axs[k, c].imshow(st(np.asarray(im, np.float32)), cmap="gray"); axs[k, c].set_title(t, fontsize=8); axs[k, c].axis("off")
            axs[k, 0].set_ylabel(Path(n).name, fontsize=7)
        plt.tight_layout(); plt.savefig(out / "preview.png", dpi=90); plt.close()


if __name__ == "__main__":
    main()
