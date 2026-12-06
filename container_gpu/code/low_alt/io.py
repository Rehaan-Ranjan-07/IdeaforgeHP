"""Serve-protocol inputs: metadata rows and UAV images.

Rows are always read with a CSV parser, never split on commas, because values can be quoted.
"""
import csv
import os

# Columns of interface/metadata.schema.json. *_gtruth is dev-set only; the evaluation removes it.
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
    """Parse the CSV header line into a list of column names; it must start with 'filename'."""
    header = next(csv.reader([line]))
    if not header or header[0] != "filename":
        raise ValueError(f"header does not start with 'filename': {header[:3]}")
    return header


def row_filename(line):
    """Return the filename (first column) of a row without parsing the rest.

    It is read separately so that an unparseable row still gets a no_match line: a missing line
    stalls the harness for 60 s and restarts the container (three failures forfeit the remaining
    frames).
    """
    row = next(csv.reader([line]))
    if not row or not row[0].strip():
        raise ValueError(f"row has no filename: {line.strip()[:60]!r}")
    return row[0]


def parse_row(header, line):
    """Parse a metadata row into a dict.

    Blank or unparseable numbers become None; a missing required column raises ValueError."""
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
    """Return the path of an image in images_dir."""
    return os.path.join(images_dir, filename)


def load_image(path):
    """Load a UAV image as a uint16 array (16-bit greyscale, 320 x 256), lens distortion not removed.

    cv2 is imported here so that an import failure cannot prevent code/run from reaching READY.
    """
    import cv2

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img
