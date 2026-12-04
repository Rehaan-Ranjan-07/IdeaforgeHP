# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/config.py; changed: the folders
# (per-folder GEOLOC_*_DIR overrides as code/run, low_alt/ subfolders of /data/models and /data/preprocess, shared DEM).
"""The fixed container paths (interface/SPEC.md section 1).

| folder            | serve      | preprocess |
|-------------------|------------|------------|
| /data/map         | read-only  | read-only  |
| /data/dataset     | read-only  | not mounted|
| /data/code        | read-only  | read-only  |
| /data/models      | read-only  | read-only  |
| /data/preprocess  | read-only  | WRITABLE   |

/tmp is the only writable path during serve: 8 GB, in memory, executable,
HOME=/tmp. It shares the 16 GB with everything else, and it is emptied
when the container stops.

On the Jetson this pipeline shares the container with high_alt, so its own files live in subfolders:
    <models>/low_alt/       samf/, configA/, thermal/, torch/, minima/   (MODELS)
    <models>/dem/           Copernicus GLO-30 tiles, shared with high_alt (DEM)
    <preprocess>/low_alt/   pyramid/, samf/, cfga/, whiten/, map_manifest.json (PREPROCESS)

Overrides for local tests (the evaluation sets none of them, so every path resolves under /data):
    GEOLOC_MAP_DIR, GEOLOC_MODELS_DIR, GEOLOC_PREPROCESS_DIR, GEOLOC_IMAGES_DIR   one folder each, the names code/run
                                                                                 and high_alt use; they win over
    GEOLOC_DATA_ROOT                                                             the old single root (default /data)
"""
import os

DATA_ROOT = os.environ.get("GEOLOC_DATA_ROOT", "/data")

MAP = os.environ.get("GEOLOC_MAP_DIR", os.path.join(DATA_ROOT, "map"))
CODE = os.path.join(DATA_ROOT, "code")
MODELS_ROOT = os.environ.get("GEOLOC_MODELS_DIR", os.path.join(DATA_ROOT, "models"))
MODELS = os.path.join(MODELS_ROOT, "low_alt")
DEM = os.path.join(MODELS_ROOT, "dem")
PREPROCESS_ROOT = os.environ.get("GEOLOC_PREPROCESS_DIR", os.path.join(DATA_ROOT, "preprocess"))
PREPROCESS = os.path.join(PREPROCESS_ROOT, "low_alt")
DATASET = os.path.join(DATA_ROOT, "dataset")
IMAGES = os.environ.get("GEOLOC_IMAGES_DIR", os.path.join(DATASET, "images"))

# The only writable location during serve. TensorRT engines, JIT kernels
# and scratch files go here, and they are built during start-up, before
# READY (not timed, 10 min limit).
SCRATCH = os.environ.get("TMPDIR", "/tmp")

# Budgets from the SPEC, for the code to check itself against.
PER_IMAGE_SECONDS = 30.0      # a later answer counts as no_match
HARD_TIMEOUT_SECONDS = 60.0   # no answer by here: no_match + container restart
STARTUP_SECONDS = 600.0       # READY must be printed within 10 minutes (TBD)
SEARCH_RADIUS_M = 5000.0      # the true position is within 5 km of (lat_sc, lon_sc)
