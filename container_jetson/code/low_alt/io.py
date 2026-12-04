# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/io.py; changed: geoloc -> low_alt in comments only.
"""Reading the serve protocol's inputs: metadata rows and UAV images.

Parse the header and every row with a CSV parser, never with a split on
commas: the SPEC says values can be quoted. `filename` is always the
first column.
"""
import csv
import os

# interface/metadata.schema.json. The *_gtruth pair is present only in the
# development set; the evaluation strips it before sending the row.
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
    """The first stdin line: the CSV header. Returns a list of names."""
    header = next(csv.reader([line]))
    if not header or header[0] != "filename":
        raise ValueError(f"header does not start with 'filename': {header[:3]}")
    return header


def row_filename(line):
    """The filename of a metadata row, without parsing the rest of it.

    `filename` is always the first column (SPEC section 3). We read it on
    its own so that a row we cannot fully parse still gets an answer: a
    no_match line costs 0, while no line at all stalls the harness for 60 s
    and then restarts the container, which counts toward the three
    failures that would forfeit every remaining image.
    """
    row = next(csv.reader([line]))
    if not row or not row[0].strip():
        raise ValueError(f"row has no filename: {line.strip()[:60]!r}")
    return row[0]


def parse_row(header, line):
    """One metadata row -> a dict with floats for the numeric columns.

    A value that is blank or unparseable becomes None rather than raising,
    so that one odd column cannot cost us the whole image. Missing
    required columns do raise: that is a contract break worth seeing in
    serve.stderr.log.
    """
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
    """Where the current image is. It is the only image in that folder."""
    return os.path.join(images_dir, filename)


def load_image(path):
    """The UAV image as a uint16 numpy array (16-bit grayscale, 320x256).

    Raw from the camera: the lens distortion is NOT removed, see
    low_alt.camera.distortion. cv2 is imported here, not at module level,
    so that an import failure cannot stop code/run from reaching READY.
    """
    import cv2

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img
