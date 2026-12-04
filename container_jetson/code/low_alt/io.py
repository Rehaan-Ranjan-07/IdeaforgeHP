"""Serve-protocol inputs: metadata rows and UAV images.

Always use a CSV parser, never split on commas: values can be quoted.
"""
import csv
import os

# interface/metadata.schema.json. *_gtruth is dev-set only; evaluation strips it.
NUMERIC = (
    "lat_sc", "lon_sc", "alt", "alt_takeoff_pt_dem",
    "yaw", "pitch", "roll",
    "cam_fx", "cam_fy", "cam_cx", "cam_cy",
    "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2",
    "lat_gtruth", "lon_gtruth",
)
REQUIRED = (
    "filename", "lat_sc", "lon_sc", "alt",
    "yaw", "pitch", "roll",
    "cam_fx", "cam_fy", "cam_cx", "cam_cy",
)


def parse_header(line):
    """Parse the CSV header line into a list of names."""
    header = next(csv.reader([line]))
    if not header or header[0] != "filename":
        raise ValueError(f"header does not start with 'filename': {header[:3]}")
    return header


def row_filename(line):
    """Filename (first column) of a row, without parsing the rest.

    Read separately so an unparseable row still gets a no_match line: no line at all
    stalls the harness 60 s and restarts the container (three failures forfeit the rest).
    """
    row = next(csv.reader([line]))
    if not row or not row[0].strip():
        raise ValueError(f"row has no filename: {line.strip()[:60]!r}")
    return row[0]


def parse_row(header, line):
    """Metadata row -> dict. Blank/unparseable numerics become None; missing required columns raise."""
    meta = dict(zip(header, next(csv.reader([line]))))
    for key in NUMERIC:
        if key in meta:
            try:
                meta[key] = float(meta[key])
            except (TypeError, ValueError):
                meta[key] = None
    missing = [k for k in REQUIRED if meta.get(k) is None]
    if missing:
        raise ValueError(f"row is missing required columns: {missing}")
    return meta


def image_path(images_dir, filename):
    """Path of the current image."""
    return os.path.join(images_dir, filename)


def load_image(path):
    """UAV image as a uint16 array (16-bit grayscale, 320x256), distortion not removed.

    cv2 is imported here so an import failure cannot stop code/run reaching READY.
    """
    import cv2

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img
