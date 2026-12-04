"""M4: offset between the image centre and the drone, and the metadata that carries it.

Why: downstream models treat each image as a nadir photo taken from directly above its
CENTRE. After nadir conversion that is false. nadir.py centres its tile on the point
the raw frame's centre was looking at, which is about alt * tan(tilt) away from the
point directly below the drone. So we:
  1. work out that offset in metres (north, east),
  2. write the IMAGE CENTRE into the lat/lon columns (what the model reads),
  3. keep the drone's own lat/lon in drone_* columns,
  4. store drone_dlat / drone_dlon, the correction to ADD to a predicted position
     at the end of the geolocalisation pipeline to get back where the drone was.

How (all inputs come from M2 and from nadir.py's own globals, see M3):
  * nadir.py builds a virtual camera that looks straight down: it rotates the real
    camera by Rot and scales by S. In the world, that camera is oriented
    R_v = R_nc @ Rot.T (R_nc from M2).
  * A tile pixel q becomes a viewing ray  K^-1 T^-1 S^-1 q  in that camera
    (K = diag(f, f, 1), T = shift to the calibration centre). Rotating the ray into
    the world with R_v and stretching it until it drops `alt` metres gives the ground
    point, in metres north / east of the point below the drone.
  * Applied to the tile's centre pixel, that is the offset. Applied to the pixel one
    row up, it gives the compass direction of the image's "up".
  * The drone's own pixel is S @ center: after nadir.py's rotation, "straight down"
    lands on the calibration centre, and S moves it into the tile.
  * The virtual camera looks straight down at flat ground, so the scale is the same
    everywhere: gsd = alt * s / f.
  * Resizing (M5) scales the image about its centre: the centre stays on the same
    ground point, so the offset in metres does not change. Pixel positions scale as
    (p + 0.5) * F - 0.5 (pixel-centre convention).
  * Metres -> degrees: 111,320 m per degree of latitude, times cos(latitude) for
    longitude (flat-earth approximation; error far below 1 cm over these distances).

Assumes flat ground at take-off height (`alt` is altitude above take-off; no DEM).
"""
import math

import numpy as np

M_PER_DEG_LAT = 111_320.0

# lat/lon columns that downstream reads as "where the photo was taken"
LATLON_COLUMNS = [("lat_sc", "lon_sc"), ("lat_gtruth", "lon_gtruth")]

OFFSET_COLUMNS = [
    "drone_lat_sc", "drone_lon_sc", "drone_lat_gtruth", "drone_lon_gtruth",
    "offset_n_m", "offset_e_m", "offset_m", "drone_dlat", "drone_dlon",
    "drone_px_x", "drone_px_y", "img_up_bearing_deg",
]


class TileGeometry:
    """Maps nadir.py tile pixels to metres (north, east) from the point below the drone."""

    def __init__(self, ns, R_nc, n_c, alt):
        """ns = nadir.py globals (M3); R_nc, n_c from M2; alt in metres above ground."""
        self.Rot, self.S, self.f = ns["Rot"], ns["S"], float(ns["f"])
        self.center, self.size, self.s = np.asarray(ns["center"]), int(ns["size"]), float(ns["s"])
        self.alt = float(alt)
        # nadir.py's rotation must bring the straight-down ray onto its optical axis
        z = self.Rot @ n_c
        self.axis_err_deg = math.degrees(math.acos(np.clip(z[2] / np.linalg.norm(z), -1, 1)))
        self.R_v = R_nc @ self.Rot.T                          # virtual nadir camera -> NED
        K = np.diag([self.f, self.f, 1.0])
        T = np.array([[1, 0, self.center[0]], [0, 1, self.center[1]], [0, 0, 1.0]])
        self._q_to_ray = np.linalg.inv(K) @ np.linalg.inv(T) @ np.linalg.inv(self.S)

    def ground(self, qx, qy):
        """Tile pixel(s) -> (north_m, east_m) relative to the drone's nadir point."""
        q = np.stack([np.atleast_1d(qx), np.atleast_1d(qy), np.ones(np.size(qx))]).astype(np.float64)
        ned = self.R_v @ (self._q_to_ray @ q)
        t = self.alt / ned[2]
        return t * ned[0], t * ned[1]

    @property
    def gsd(self):
        """Metres per tile pixel (uniform over the tile)."""
        return self.alt * self.s / self.f

    @property
    def drone_px(self):
        """Tile pixel directly above which the drone is."""
        p = self.S @ np.array([self.center[0], self.center[1], 1.0])
        return p[0] / p[2], p[1] / p[2]

    def centre_offset(self):
        """(north_m, east_m) of the tile centre relative to the drone, and the compass
        bearing of the image's 'up' direction (degrees clockwise from north)."""
        half = (self.size - 1) / 2
        n, e = (float(v[0]) for v in self.ground(half, half))
        un, ue = (float(v[0]) for v in self.ground(half, half - 1))
        return n, e, math.degrees(math.atan2(ue - e, un - n)) % 360.0


def scale_pixel(p, F):
    """Pixel coordinate after resizing the image by factor F about its centre."""
    return (p + 0.5) * F - 0.5


def metres_to_deg(north_m, east_m, lat_deg):
    return north_m / M_PER_DEG_LAT, east_m / (M_PER_DEG_LAT * math.cos(math.radians(lat_deg)))


def offset_fields(row, off_n, off_e, bearing, drone_px, F):
    """Metadata changes for one frame.

    row: original metadata row. Returns a dict that replaces the lat/lon columns with
    the image centre and adds OFFSET_COLUMNS.
    """
    rec = {}
    for la, lo in LATLON_COLUMNS:
        d_lat, d_lon = float(row[la]), float(row[lo])
        rec["drone_" + la], rec["drone_" + lo] = row[la], row[lo]
        dlat, dlon = metres_to_deg(off_n, off_e, d_lat)
        rec[la], rec[lo] = f"{d_lat + dlat:.8f}", f"{d_lon + dlon:.8f}"
    c_lat = float(rec["lat_gtruth"])
    back_lat, back_lon = metres_to_deg(-off_n, -off_e, c_lat)
    rec.update(
        offset_n_m=round(off_n, 3), offset_e_m=round(off_e, 3), offset_m=round(math.hypot(off_n, off_e), 3),
        drone_dlat=f"{back_lat:.9f}", drone_dlon=f"{back_lon:.9f}",
        drone_px_x=round(scale_pixel(drone_px[0], F), 2), drone_px_y=round(scale_pixel(drone_px[1], F), 2),
        img_up_bearing_deg=round(bearing, 3),
    )
    return rec


def recover_drone(pred_lat, pred_lon, drone_dlat, drone_dlon):
    """End of the geolocalisation pipeline: predicted image-centre position -> drone position."""
    return pred_lat + float(drone_dlat), pred_lon + float(drone_dlon)
