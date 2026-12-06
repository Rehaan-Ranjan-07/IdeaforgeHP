"""Fixed container paths (interface/SPEC.md section 1) and the time limits of the evaluation.

| folder            | serve      | preprocess |
|-------------------|------------|------------|
| /data/map         | read-only  | read-only  |
| /data/dataset     | read-only  | not mounted|
| /data/code        | read-only  | read-only  |
| /data/models      | read-only  | read-only  |
| /data/preprocess  | read-only  | WRITABLE   |

/tmp is the only writable path during serve (8 GB, in memory, executable, HOME=/tmp).

The container is shared with high_alt, so low_alt's files live in subfolders:
    <models>/low_alt/       samf/, configA/, thermal/, torch/, minima/   (MODELS)
    <models>/dem/           Copernicus GLO-30 tiles, shared with high_alt (DEM)
    <preprocess>/low_alt/   pyramid/, samf/, cfga/, whiten/, map_manifest.json (PREPROCESS)

Overrides for local tests (unset in the evaluation): GEOLOC_MAP_DIR, GEOLOC_MODELS_DIR,
GEOLOC_PREPROCESS_DIR, GEOLOC_IMAGES_DIR; they take precedence over GEOLOC_DATA_ROOT (default /data).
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

# The only writable path during serve: TensorRT engines, JIT kernels, scratch (built before READY).
SCRATCH = os.environ.get("TMPDIR", "/tmp")

# Limits from the SPEC.
PER_IMAGE_SECONDS = 30.0      # A later answer counts as no_match.
HARD_TIMEOUT_SECONDS = 60.0   # No answer by then: no_match and a container restart.
STARTUP_SECONDS = 600.0       # READY must be printed within 10 minutes.
SEARCH_RADIUS_M = 5000.0      # The true position is within 5 km of (lat_sc, lon_sc).
