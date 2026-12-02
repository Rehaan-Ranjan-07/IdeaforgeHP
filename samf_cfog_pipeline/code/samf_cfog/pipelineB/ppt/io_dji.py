"""Read DJI image metadata (XMP drone-dji tags + EXIF GPS) without exiftool."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .camera import Camera

XMP_KEYS = {
    "AbsoluteAltitude": "abs_alt", "RelativeAltitude": "rel_alt",
    "GimbalYawDegree": "g_yaw", "GimbalPitchDegree": "g_pitch", "GimbalRollDegree": "g_roll",
    "FlightYawDegree": "f_yaw", "FlightPitchDegree": "f_pitch", "FlightRollDegree": "f_roll",
}

# DJI FC6310 (Phantom 4 Pro/Advanced): 1" sensor 13.2 mm wide, 5472 px wide, 8.8 mm lens.
FC6310_SENSOR_W_MM = 13.2
FC6310_FULL_W_PX = 5472


def _rational(v) -> float:
    try:
        return float(v)
    except TypeError:
        return float(v[0]) / float(v[1])


def _dms(dms, ref) -> float:
    d, m, s = (_rational(x) for x in dms)
    val = d + m / 60 + s / 3600
    return -val if ref in ("S", "W") else val


def read_dji_meta(path) -> dict:
    from PIL import Image, ImageFile
    from PIL.ExifTags import GPSTAGS, TAGS
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(256 * 1024)
    meta = {"file": path.name}
    i, j = head.find(b"<x:xmpmeta"), head.find(b"</x:xmpmeta>")
    if i >= 0 and j > i:
        xmp = head[i:j].decode("utf8", "ignore")
        for k, v in re.findall(r'drone-dji:(\w+)="([^"]*)"', xmp):
            if k in XMP_KEYS:
                meta[XMP_KEYS[k]] = float(v)
    with Image.open(path) as im:
        meta["width"], meta["height"] = im.size
        ex = im.getexif()
        tags = {TAGS.get(k, k): v for k, v in ex.items()}
        tags.update({TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items()})
        gps = {GPSTAGS.get(k, k): v for k, v in ex.get_ifd(0x8825).items()}
    meta["model"] = str(tags.get("Model", "")).strip("\x00 ").strip()
    meta["datetime"] = str(tags.get("DateTimeOriginal", tags.get("DateTime", "")))
    meta["focal_mm"] = _rational(tags["FocalLength"]) if "FocalLength" in tags else np.nan
    if "GPSLatitude" in gps:
        meta["lat"] = _dms(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N"))
        meta["lon"] = _dms(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E"))
        meta["gps_alt"] = _rational(gps.get("GPSAltitude", np.nan))
    return meta


def read_xmp(path, max_bytes=512 * 1024) -> dict:
    """All drone-dji XMP fields of a DJI image (numbers as float, the rest as str)."""
    with open(path, "rb") as f:
        head = f.read(max_bytes)
    i, j = head.find(b"<x:xmpmeta"), head.find(b"</x:xmpmeta>")
    out = {}
    if i >= 0 and j > i:
        for k, v in re.findall(r'drone-dji:(\w+)="([^"]*)"', head[i:j].decode("utf8", "ignore")):
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def read_dji_thermal_raw(path, shape=(512, 640)) -> np.ndarray:
    """Raw 16-bit heat image hidden in a DJI R-JPEG (M3T/M30T/H20T/M4T): the APP3 segments,
    joined in order, hold shape[0] x shape[1] little-endian uint16 values."""
    b = Path(path).read_bytes()
    if b[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    pos, chunks = 2, []
    while pos + 4 <= len(b) and b[pos] == 0xFF:
        marker = b[pos + 1]
        if marker == 0xDA:  # start of compressed image data: no more metadata segments
            break
        seg_len = int.from_bytes(b[pos + 2:pos + 4], "big")
        if marker == 0xE3:
            chunks.append(b[pos + 4:pos + 2 + seg_len])
        pos += 2 + seg_len
    raw = b"".join(chunks)
    need = shape[0] * shape[1] * 2
    if len(raw) < need:
        raise ValueError(f"only {len(raw)} raw bytes, expected {need}")
    return np.frombuffer(raw[:need], "<u2").reshape(shape).copy()


def scan_folder(folder, cache_csv=None):
    """Metadata for every JPG in a folder as a DataFrame (cached to CSV if a path is given)."""
    import pandas as pd
    if cache_csv and Path(cache_csv).exists():
        return pd.read_csv(cache_csv)
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    df = pd.DataFrame([read_dji_meta(p) for p in files])
    if cache_csv:
        Path(cache_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
    return df


def fc6310_camera(width: int = 5472, height: int = 3078, focal_mm: float = 8.8, dist=()) -> Camera:
    """Nominal FC6310 intrinsics (no calibration supplied). 16:9 frames crop the sensor height."""
    fx = focal_mm / (FC6310_SENSOR_W_MM / FC6310_FULL_W_PX) * (width / FC6310_FULL_W_PX)
    return Camera(width, height, fx, fx, (width - 1) / 2.0, (height - 1) / 2.0, tuple(dist), "pinhole")
