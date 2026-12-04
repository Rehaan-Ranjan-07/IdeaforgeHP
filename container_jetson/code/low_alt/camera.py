# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/camera.py; unchanged apart from this line.
"""Camera and geometry helpers. Standard library only, so the tests can
run them without a container.

The metadata columns are defined in interface/metadata.schema.json.
Angles are degrees. yaw/pitch/roll are body-to-NED in ZYX order,
R = Rz(yaw) Ry(pitch) Rx(roll), on FRD body axes, and any of them can
arrive in [0, 360): 352 means -8.
"""
import math

# Scoring constants, copied from kit/harness/score.py so that our own
# estimates of "is this answer good enough" use the official numbers.
SIGMA_FLOOR_M = 8.0
GSD_FACTOR = 3.0
MIN_ALT_M = 100.0
EARTH_RADIUS_M = 6371008.8


def wrap180(deg):
    """Map an angle in [0, 360) (or any range) to (-180, 180]."""
    d = (float(deg) + 180.0) % 360.0 - 180.0
    return d + 360.0 if d <= -180.0 else d


def attitude(meta):
    """(yaw, pitch, roll) in degrees, each wrapped to (-180, 180]."""
    return (wrap180(meta["yaw"]), wrap180(meta["pitch"]), wrap180(meta["roll"]))


def intrinsics(meta):
    """(fx, fy, cx, cy) in pixels."""
    return (meta["cam_fx"], meta["cam_fy"], meta["cam_cx"], meta["cam_cy"])


def distortion(meta):
    """(k1, k2, p1, p2, k3) in the OpenCV order, zeros where absent.

    The images are raw from the camera: the distortion is NOT removed.
    """
    g = lambda k: float(meta.get(k) or 0.0)   # noqa: E731
    return (g("cam_k1"), g("cam_k2"), g("cam_p1"), g("cam_p2"), g("cam_k3"))


def gsd_m_per_px(meta):
    """Ground sample distance of the UAV image, metres per pixel.

    This is the scoring definition from kit/harness/score.py:
        GSD = max(alt, 100) / cam_fx
    It uses `alt` (height above the take-off point), not a terrain-
    corrected height, and it floors the altitude at 100 m.
    """
    return max(float(meta["alt"]), MIN_ALT_M) / float(meta["cam_fx"])


def sigma_m(meta):
    """The scoring tolerance: sqrt(8^2 + (3 * GSD)^2) metres.

    Bands: <=1 sigma +10, <=2 +6, <=4 +3, <=8 0, >8 -20, no_match 0.
    A boundary hit gets the better band.
    """
    return math.sqrt(SIGMA_FLOOR_M ** 2 + (GSD_FACTOR * gsd_m_per_px(meta)) ** 2)


def points_for_error(error_m, meta):
    """What an answer this far from the truth would score. Our own
    confidence gate uses it: below -0 expected value, answer no_match."""
    s = sigma_m(meta)
    for mult, pts in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if error_m <= mult * s:
            return pts
    return -20


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (the scoring metric)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def metres_per_degree(lat):
    """(north, east) metres per degree of latitude/longitude at `lat`.

    Deliberately on the same sphere the scoring measures on (haversine,
    R = 6371008.8 m), NOT on the WGS84 ellipsoid. The error is what gets
    scored, so our metres and the scorer's metres must be the same metres.
    Using ellipsoidal degrees here instead costs about 0.4 % -- roughly
    20 m at the 5 km search radius, which is past 2 sigma at most
    altitudes, i.e. real points.
    """
    per_deg = EARTH_RADIUS_M * math.pi / 180.0
    return (per_deg, per_deg * math.cos(math.radians(lat)))


def offset_to_latlon(lat, lon, north_m, east_m):
    """Shift (lat, lon) by a local north/east offset in metres."""
    n, e = metres_per_degree(lat)
    return (lat + north_m / n, lon + east_m / e)
