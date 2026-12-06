"""Decide how much of the DEM height correction to trust for one frame. Lengths are in metres.

The DEM sets the height above ground h = alt - w * dz, with dz = z_ground - z_takeoff. A constant DEM / take-off offset e
makes h wrong by e (and the photo scale by e / h). Development evidence: at Dahisar (100-350 m) a ~6 m offset between
Copernicus GLO-30 (a surface model) and the metadata take-off height made the DEM correction harmful; at Pokhran (high,
bare desert) it helped.

  e     DEM vertical error budget: dsm (GLO-30, SRTM, ALOS, CartoDEM) 6, dtm (FABDEM, LiDAR) 3, minus 1.5 if the take-off
        height is read from the same DEM.
  tol   relative height error the matcher tolerates (1.5 %).
  1. Altitude ramp: h_safe = e / tol (above it, the worst DEM error e / h is below tol); w_alt ramps 0 -> 1 from h_safe
     to 2 h_safe.
  2. Terrain override: |dz| from k_lo * e (w = 0) to k_hi * e (w = 1) is a real correction even at low altitude.
  w = max(w_alt, w_terrain).

Per-cell terrain orthorectification is used only when w = 1 and the footprint relief (p95 - p5) >= max(k_rel * e_rel, tol * h).
Optional datum check: given the take-off lat/lon, the gate reads the take-off ground height from the same DEM and warns
when the metadata take-off height disagrees by more than e.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

E_BY_TYPE = {"dsm": 6.0, "dtm": 3.0}


@dataclass
class DemGate:
    dem_type: str = "dsm"           # dsm | dtm
    e_abs: float | None = None      # override the error budget (m)
    same_dem_takeoff: bool = False  # take-off ground read from the same DEM -> e reduced by same_dem_bonus
    same_dem_bonus: float = 1.5
    tol: float = 0.015              # tolerated relative height error
    k_lo: float = 2.0               # terrain override starts at |dz| = k_lo * e
    k_hi: float = 4.0               # ... full at k_hi * e
    e_rel: float = 1.5              # point-to-point DEM noise (m), for the per-cell terrain ortho test
    k_rel: float = 2.0
    log: list = field(default_factory=list, repr=False)

    @classmethod
    def from_calib(cls, cfg):
        """Build a gate from a settings value: None / False -> None, True / {} -> defaults, dict -> known fields only."""
        if cfg is None or cfg is False:
            return None
        if cfg is True or cfg == {}:
            return cls()
        known = {k: v for k, v in dict(cfg).items() if k in cls.__dataclass_fields__ and k != "log"}
        return cls(**known)

    @property
    def e(self) -> float:
        """Return the DEM vertical error budget (m), at least 0.5."""
        e = float(self.e_abs) if self.e_abs is not None else E_BY_TYPE.get(self.dem_type, 6.0)
        return max(0.5, e - (self.same_dem_bonus if self.same_dem_takeoff else 0.0))

    @property
    def h_safe(self) -> float:
        return self.e / self.tol

    def weight(self, alt, dz):
        """Return the share (0..1) of dz to apply at altitude alt above take-off."""
        alt, dz = np.asarray(alt, float), np.asarray(dz, float)
        hs = self.h_safe
        w_alt = np.clip((alt - hs) / hs, 0.0, 1.0)                       # 0 below h_safe, 1 from 2 h_safe
        lo, hi = self.k_lo * self.e, self.k_hi * self.e
        w_ter = np.clip((np.abs(dz) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return np.maximum(w_alt, w_ter)

    def terrain_ortho(self, alt, w, relief):
        """Return True if per-cell terrain orthorectification applies; relief = p95 - p5 of the DEM in the footprint (m)."""
        if w < 1.0 or relief is None or not np.isfinite(relief):
            return False
        return bool(relief >= max(self.k_rel * self.e_rel, self.tol * float(alt)))

    def explain(self, alt, dz, relief=None):
        """Return the gate's quantities for one frame as a dict, for logs."""
        w = float(self.weight(alt, dz))
        return dict(e=self.e, h_safe=self.h_safe, w=w, terrain_ortho=self.terrain_ortho(alt, w, relief),
                    rel_effect=float(abs(dz) / max(alt, 1.0)), rel_risk=float(self.e / max(alt, 1.0)))


def footprint_relief(dem, lat, lon, alt, fx, width, height, n=9):
    """Return p95 - p5 of the DEM heights over the nadir footprint (n x n samples); None if outside the DEM."""
    hw, hh = 0.5 * width / fx * alt, 0.5 * height / fx * alt
    nn, ee = np.meshgrid(np.linspace(-hh, hh, n), np.linspace(-hw, hw, n), indexing="ij")
    la = lat + np.degrees(nn / 6378137.0)
    lo = lon + np.degrees(ee / (6378137.0 * np.cos(np.radians(lat))))
    z = dem.height(la.ravel(), lo.ravel())
    z = z[np.isfinite(z)]
    if z.size < n:
        return None
    p5, p95 = np.percentile(z, [5, 95])
    return float(p95 - p5)


@dataclass
class RampDemGate(DemGate):
    """DemGate with an explicit altitude ramp h_off -> h_full (m above take-off).

    h_full defaults to 2 * h_off; with both None the gate behaves as DemGate.
    """
    h_off: float | None = None
    h_full: float | None = None

    @property
    def h_safe(self) -> float:
        return super().h_safe if self.h_off is None else float(self.h_off)

    def weight(self, alt, dz):
        if self.h_off is None and self.h_full is None:
            return super().weight(alt, dz)
        h_off = self.h_safe
        h_full = float(self.h_full) if self.h_full is not None else 2.0 * h_off
        alt, dz = np.asarray(alt, float), np.asarray(dz, float)
        w_alt = np.clip((alt - h_off) / max(h_full - h_off, 1e-6), 0.0, 1.0)
        lo, hi = self.k_lo * self.e, self.k_hi * self.e
        w_ter = np.clip((np.abs(dz) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return np.maximum(w_alt, w_ter)
