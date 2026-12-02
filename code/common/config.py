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

DATA_ROOT exists only so the tests can drive code/run outside a container.
The evaluation never sets it, so every path below resolves under /data.
"""
import os

DATA_ROOT = os.environ.get("GEOLOC_DATA_ROOT", "/data")

MAP = os.path.join(DATA_ROOT, "map")
# The code tree this file lives in (code/common/config.py -> code/). In the container it is /data/code.
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD_PARTY = os.path.join(CODE, "third_party")
MODELS = os.path.join(DATA_ROOT, "models")
PREPROCESS = os.path.join(DATA_ROOT, "preprocess")
DATASET = os.path.join(DATA_ROOT, "dataset")
IMAGES = os.path.join(DATASET, "images")

# The only writable location during serve. TensorRT engines, JIT kernels
# and scratch files go here, and they are built during start-up, before
# READY (not timed, 10 min limit).
SCRATCH = os.environ.get("TMPDIR", "/tmp")

# Budgets from the SPEC, for the code to check itself against.
PER_IMAGE_SECONDS = 30.0      # a later answer counts as no_match
HARD_TIMEOUT_SECONDS = 60.0   # no answer by here: no_match + container restart
STARTUP_SECONDS = 600.0       # READY must be printed within 10 minutes (TBD)
SEARCH_RADIUS_M = 5000.0      # the true position is within 5 km of (lat_sc, lon_sc)

# Altitude split between the two pipelines. `alt` is the UAV altitude above the take-off point, metres.
# alt < ALT_SPLIT_M goes to the low-altitude pipeline, alt >= ALT_SPLIT_M to the high-altitude one.
ALT_SPLIT_M = 1000.0

# Which low-altitude pipeline serves alt < ALT_SPLIT_M, and which one code/preprocess prepares the map for (only that one):
#   "low_alt"         retrieval + CFOG rerank + MINIMA-ELoFTR + frozen R2na_x3 rule (pipelines/low_alt, the validated default)
#   "low_alt_blocks"  SAMF-D1 + Config A retrieval, CFOG check of 50 places, block-evidence answer rule (pipelines/low_alt_blocks)
# The evaluation sets no environment, so the default below is what runs there; GEOLOC_LOW_ALT_PIPELINE overrides it for our own tests.
# No check here: code/run imports this before READY. An unknown name fails to import in common.pipelines, and that band answers no_match.
LOW_ALT_PIPELINES = ("low_alt", "low_alt_blocks")
LOW_ALT_PIPELINE = os.environ.get("GEOLOC_LOW_ALT_PIPELINE", "low_alt")
