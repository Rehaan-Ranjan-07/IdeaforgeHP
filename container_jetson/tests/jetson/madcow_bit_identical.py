"""Both pipelines' MaDCoW, torch vs NumPy (default numerics), on synthetic frames: bit-identical mesh, maps and mask?

  high_alt: image_proc/tirpp/madcow.py            vs image_proc/tirpp/madcow_np.py   (Preprocessor, HIGH_ALT_MADCOW)
  low_alt:  third_party/newprep/tirpp/madcow.py   vs low_alt/madcow_np.py            (prep_v2, GEOLOC_PREP_MADCOW_IMPL)

Run inside the Jetson image (on the Jetson, or under qemu cortex-a78ae):
    python3 madcow_bit_identical.py [seeds...]          (default seeds 0-3)
Every line must say BIT-IDENTICAL. Also prints both timings per frame (meaningful on the device only).

Version 7.1.0 / low_alt 1.1.0 (2026-12-04).
"""
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2] / "code"
sys.path.insert(0, str(CODE))
sys.path.append(str(CODE / "low_alt" / "third_party" / "newprep"))        # vendored top-level `tirpp`, as prep_v2 does
import cv2
import numpy as np
import torch

torch.set_num_threads(1)
from high_alt.image_proc.tirpp import madcow as ha_torch, madcow_np as ha_np          # noqa: E402
from high_alt.image_proc.tirpp.enhance import robust_normalize                       # noqa: E402
from high_alt.image_proc.tirpp.geometry import Camera                                # noqa: E402
from tirpp import madcow as la_torch                                                  # noqa: E402
from tirpp.geometry import Camera as LowCamera                                        # noqa: E402
from low_alt import madcow_np as la_np                                                # noqa: E402

META = dict(cam_fx=202.4, cam_fy=202.3, cam_cx=163.5, cam_cy=121.7, cam_k1=-0.2776, cam_k2=0.0649, cam_k3=0.0,
            cam_p1=0.00086, cam_p2=-0.00014)


def scene(seed, W=320, H=256):
    """Rectilinear scene (straight roads, compact hot objects near the margins) seen through the lens, normalised."""
    rng = np.random.default_rng(seed); cam = Camera.from_metadata_row(META); K, D = cam.K, cam.D
    Wc, Hc = 2 * W, 2 * H; Kc = K.copy(); Kc[0, 2] = Wc / 2; Kc[1, 2] = Hc / 2
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    img = (20700 + 120 * np.sin(xx / (25 + 10 * rng.random())) * np.cos(yy / (31 + 10 * rng.random()))).astype(np.float32)
    for _ in range(rng.integers(3, 6)):
        p = rng.random(2) * [Wc, Hc]; ang = rng.random() * np.pi; d = np.array([np.cos(ang), np.sin(ang)]) * 2000
        cv2.line(img, tuple(int(v) for v in p - d), tuple(int(v) for v in p + d), float(20700 + rng.choice([-400, 450])),
                 int(rng.integers(3, 8)))
    for _ in range(rng.integers(4, 9)):
        r = (0.55 + 0.4 * rng.random()) * min(Wc, Hc) / 2; a = rng.random() * 2 * np.pi
        c = (int(Wc / 2 + r * np.cos(a) * Wc / Hc), int(Hc / 2 + r * np.sin(a)))
        cv2.rectangle(img, (c[0] - 9, c[1] - 7), (c[0] + 9, c[1] + 7), float(20700 + 900 + 300 * rng.random()), -1)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    u = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), K, D, P=Kc).reshape(H, W, 2)
    raw = cv2.remap(img, u[..., 0].astype(np.float32), u[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101)
    raw = np.clip(raw + rng.normal(0, 15, raw.shape), 0, 65535).astype(np.uint16)
    return robust_normalize(raw.astype(np.float32), None, 0.1, 99.9)[0]


def compare(label, torch_mod, np_mod, cam, img):
    t = time.perf_counter(); ref = torch_mod.MaDCoWWarper(cam, mode="rect").prepare(img); tt = time.perf_counter() - t
    t = time.perf_counter(); got = np_mod.MaDCoWWarper(cam, mode="rect").prepare(img); tn = time.perf_counter() - t
    same = all(np.array_equal(getattr(got, k), getattr(ref, k)) for k in ("_P", "map_x", "map_y", "mask"))
    print(f"  {label}: {'BIT-IDENTICAL' if same else 'DIFFERENT'} mesh max|d| {np.abs(got._P - ref._P).max():.1e} "
          f"| torch {tt:.2f} s, numpy {tn:.2f} s", flush=True)
    return same


nm = ha_np._auto_numerics()
print("numerics:", "None (not aarch64 / no system OpenBLAS: NumPy rounding, not bit-identical)" if nm is None else
      f"lanes {nm.lanes}, axpy {nm.axpy_mode}, norm_fused {nm.norm_fused}, blas {nm.blas.path}", flush=True)
ok = True
for seed in [int(a) for a in sys.argv[1:]] or range(4):
    img = scene(seed)
    print(f"seed {seed}:", flush=True)
    ok &= compare("high_alt", ha_torch, ha_np, Camera.from_metadata_row(META), img)
    ok &= compare("low_alt ", la_torch, la_np, LowCamera.from_metadata_row(META), img)
print("ALL BIT-IDENTICAL" if ok else "SOME FRAMES DIFFER")
sys.exit(0 if ok else 1)
