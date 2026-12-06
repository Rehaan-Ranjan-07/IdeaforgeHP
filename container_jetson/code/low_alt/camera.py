"""Camera, geometry and scoring helpers (standard library only).

Angles are in degrees; yaw/pitch/roll are body-to-NED, R = Rz(yaw) Ry(pitch) Rx(roll), with FRD body axes.
Any angle may arrive in [0, 360): 352 means -8.
"""
import math

# Scoring constants from kit/harness/score.py.
SIGMA_FLOOR_M = 8.0
GSD_FACTOR = 3.0
MIN_ALT_M = 100.0
EARTH_RADIUS_M = 6371008.8


def wrap180(deg):
    """Wrap an angle to (-180, 180]."""
    d = (float(deg) + 180.0) % 360.0 - 180.0
    return d + 360.0 if d <= -180.0 else d


def attitude(meta):
    """Return (yaw, pitch, roll) in degrees, wrapped to (-180, 180]."""
    return (wrap180(meta["yaw"]), wrap180(meta["pitch"]), wrap180(meta["roll"]))


def intrinsics(meta):
    """Return (fx, fy, cx, cy) in pixels."""
    return (meta["cam_fx"], meta["cam_fy"], meta["cam_cx"], meta["cam_cy"])


def distortion(meta):
    """Return (k1, k2, p1, p2, k3) in OpenCV order, 0 where absent. The images are not undistorted."""
    g = lambda k: float(meta.get(k) or 0.0)   # noqa: E731
    return (g("cam_k1"), g("cam_k2"), g("cam_p1"), g("cam_p2"), g("cam_k3"))


def gsd_m_per_px(meta):
    """Return the scoring GSD in m/px: max(alt, 100) / cam_fx.

    `alt` is the height above take-off, not terrain-corrected."""
    return max(float(meta["alt"]), MIN_ALT_M) / float(meta["cam_fx"])


def sigma_m(meta):
    """Return the scoring tolerance sigma = sqrt(8^2 + (3 GSD)^2) in metres.

    Scoring bands: <= 1 sigma +10, <= 2 sigma +6, <= 4 sigma +3, <= 8 sigma 0, > 8 sigma -20, no_match 0.
    An error exactly on a boundary gets the better band.
    """
    return math.sqrt(SIGMA_FLOOR_M ** 2 + (GSD_FACTOR * gsd_m_per_px(meta)) ** 2)


def points_for_error(error_m, meta):
    """Return the points an answer `error_m` metres from the truth would score."""
    s = sigma_m(meta)
    for mult, pts in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if error_m <= mult * s:
            return pts
    return -20


def haversine_m(lat1, lon1, lat2, lon2):
    """Return the great-circle distance in metres (the scoring metric)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def metres_per_degree(lat):
    """Return (north, east) metres per degree at `lat`.

    Uses the scorer's sphere (haversine, R = 6371008.8 m), not WGS84: ellipsoidal degrees
    would differ by ~0.4 %, ~20 m at the 5 km search radius.
    """
    per_deg = EARTH_RADIUS_M * math.pi / 180.0
    return (per_deg, per_deg * math.cos(math.radians(lat)))


def offset_to_latlon(lat, lon, north_m, east_m):
    """Return (lat, lon) shifted by a north/east offset in metres."""
    n, e = metres_per_degree(lat)
    return (lat + north_m / n, lon + east_m / e)
