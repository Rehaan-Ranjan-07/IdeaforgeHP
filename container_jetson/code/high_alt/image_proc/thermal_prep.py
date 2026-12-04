"""Raw 16-bit thermal frame -> sensor corrections -> Restormer, BEFORE PPT rectification (raw sensor grid).
Plug into the localisation pipeline (scripts/run_frame.py), just before loc.locate():

    from thermal_prep import ThermalPrep
    prep = ThermalPrep("camera_maps.npz", "restormer_thermal_merged.pth")      # once
    img, info = prep(img)                                                      # every frame
    o = loc.locate(img, r._asdict())

Every step is blind (one frame, no clean image). Output stays > 0 because the pipeline treats 0 as 'empty'."""
import numpy as np, cv2, torch
from high_alt.image_proc.restormer_arch import Restormer

class ThermalPrep:
    def __init__(self, maps_npz, restormer_ckpt=None, device=None, night_range_thr=760.0, devignette=True, destripe=True, tta=False):
        M = np.load(maps_npz); self.V = {"day": M["V_day"].astype(np.float32), "night": M["V_night"].astype(np.float32)}
        self.thr, self.do_vig, self.do_str, self.tta = night_range_thr, devignette, destripe, tta
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu"); self.net = None
        if restormer_ckpt:
            ck = torch.load(restormer_ckpt, map_location="cpu", weights_only=True)
            self.net = Restormer(1, 1); self.net.load_state_dict(ck.get("params", ck)); self.net = self.net.to(self.dev).eval()

    def day_night(self, x):
        p1, p99 = np.percentile(x, [1, 99]); return "night" if self.thr > (p99 - p1) else "day"

    def devignette(self, x, dn):
        V = self.V[dn]; lp = cv2.GaussianBlur(x, (0, 0), 24); lp = lp - lp[112:144, 140:180].mean()
        m = np.abs(V) > 40; amp = float(np.clip(np.sum(lp[m] * V[m]) / max(float(np.sum(V[m] ** 2)), 1e-9), 0, 2.5))
        return x - amp * V

    @staticmethod
    def destripe(x):
        hp = x - cv2.GaussianBlur(x, (0, 0), 2.0)
        g = cv2.GaussianBlur(x, (0, 0), 1.5); gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        hpm = np.where(gm > np.percentile(gm, 60), np.nan, hp)
        col = np.nan_to_num(np.nanmedian(hpm, axis=0)); row = np.nan_to_num(np.nanmedian(hpm, axis=1))
        col -= cv2.GaussianBlur(col[None], (0, 0), 4)[0]; row -= cv2.GaussianBlur(row[None], (0, 0), 4)[0]
        return x - col[None, :] - row[:, None]

    @torch.no_grad()
    def restore(self, x):
        lo, hi = np.percentile(x, [0.5, 99.5]); sc = max(float(hi - lo), 1.0)
        def run(a):
            t = torch.from_numpy(np.ascontiguousarray((a - lo) / sc, dtype=np.float32))[None, None].to(self.dev)
            return self.net(t)[0, 0].float().cpu().numpy()
        if not self.tta: out = run(x)
        else:
            out = np.zeros_like(x, dtype=np.float64)
            for rot in range(4):
                for flip in (False, True):
                    a = np.rot90(x[:, ::-1] if flip else x, rot); o = np.rot90(run(a), -rot); out += o[:, ::-1] if flip else o
            out /= 8
        return (out * sc + lo).astype(np.float32)

    def __call__(self, img16):
        x = img16.astype(np.float32); dn = self.day_night(x)
        if self.do_vig: x = self.devignette(x, dn)
        if self.do_str: x = self.destripe(x)
        if self.net is not None: x = self.restore(x)
        return (x - x.min() + 1.0).astype(np.float32), dict(day_night=dn)
