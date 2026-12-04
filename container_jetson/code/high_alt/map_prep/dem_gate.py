"""DEM gate: how much of the DEM to trust for one frame, for any dataset (not tuned to Dahisar or Pokaran).

Why a gate at all
-----------------
The DEM changes the photo's height above ground by dz = z_ground - z_takeoff:  h = alt - w * dz.
If the DEM (or the take-off height it is compared with) is off by a constant e, the height is off by e, and the
photo's scale by e / h. Dev evidence: at Dahisar (100-350 m) a ~6 m offset between Copernicus GLO-30 (a surface
model: roofs, trees) and the metadata take-off height made the DEM hurt (pair test: +0.46 m median, worse in 65%
of pairs); removing that constant removed the penalty. At Pokaran (high altitude, bare desert, large terrain
differences) the DEM helped. Both follow from one rule: compare what the DEM can fix with what it can break.

The rule (all lengths in metres, per frame)
-------------------------------------------
  e     = DEM vertical error budget: absolute offset vs the take-off reference. Defaults by DEM type:
            dsm  (Copernicus GLO-30, SRTM, ALOS, CartoDEM)  6 m   - canopy / buildings + datum mismatch
            dtm  (bare earth: FABDEM, LiDAR DTM)              3 m
            same (take-off height read from the SAME DEM)     -1.5 m off the above (no datum mismatch)
  tol   = relative height error the matcher tolerates (default 1.5 %): a photo-scale error below this costs
          (almost) nothing; above it the match degrades.

  1. Altitude cutoff (derived, not hand-picked):  h_safe = e / tol.
       The worst the DEM can do is e / h. Above h_safe that is below tol -> the DEM is safe.
       Full trust from 2 x h_safe; linear ramp in between.
       e = 6 m (Copernicus)  -> h_safe = 400 m, full from 800 m
       e = 3 m (FABDEM)      -> 200 m / 400 m
       e = 2 m (same-DEM)    -> 133 m / 267 m
  2. Terrain override at any altitude: if the DEM says the ground differs from the take-off ground by much
     more than its own error (|dz| >= k_lo * e, full at k_hi * e; defaults 2 and 4 -> 12 / 24 m for Copernicus),
     the correction is real and applied even at low altitude (low flight over hills, take-off in a valley).
  3. Irrelevance check: if both |dz| and e are below tol * h, the DEM changes nothing measurable; the weight
     from 1-2 is kept (harmless either way).
  w = max(w_alt, w_terrain).

  Per-cell terrain ortho (TerrainRectifier "dem") only when the scalar correction is trusted (w = 1) AND the
  terrain inside the footprint varies by more than both the DEM's relative noise and the scale tolerance:
     relief_p95-p5 >= max(k_rel * e_rel, tol * h)        (e_rel = 1.5 m point-to-point noise, k_rel = 2)
  Flat sites (Dahisar: 0.7 m roughness) never get it; hilly sites do.

Optional datum check: give the take-off lat/lon (calib "takeoff_latlon" or metadata takeoff_lat/takeoff_lon)
and the gate reads the take-off ground from the same DEM (no datum mismatch, e reduced), and warns when the
metadata take-off height disagrees with the DEM there by more than e.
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
        if cfg is None or cfg is False:
            return None
        if cfg is True or cfg == {}:
            return cls()
        known = {k: v for k, v in dict(cfg).items() if k in cls.__dataclass_fields__ and k != "log"}
        return cls(**known)

    @property
    def e(self) -> float:
        e = float(self.e_abs) if self.e_abs is not None else E_BY_TYPE.get(self.dem_type, 6.0)
        return max(0.5, e - (self.same_dem_bonus if self.same_dem_takeoff else 0.0))

    @property
    def h_safe(self) -> float:
        return self.e / self.tol

    def weight(self, alt, dz):
        """Share (0..1) of the DEM correction dz to apply at altitude alt (above take-off). Vectorised."""
        alt, dz = np.asarray(alt, float), np.asarray(dz, float)
        hs = self.h_safe
        w_alt = np.clip((alt - hs) / hs, 0.0, 1.0)                       # 0 below h_safe, 1 from 2 h_safe
        lo, hi = self.k_lo * self.e, self.k_hi * self.e
        w_ter = np.clip((np.abs(dz) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return np.maximum(w_alt, w_ter)

    def terrain_ortho(self, alt, w, relief):
        """Per-cell terrain ortho worth it? relief = p95 - p5 of the DEM inside the footprint (m)."""
        if w < 1.0 or relief is None or not np.isfinite(relief):
            return False
        return bool(relief >= max(self.k_rel * self.e_rel, self.tol * float(alt)))

    def explain(self, alt, dz, relief=None):
        w = float(self.weight(alt, dz))
        return dict(e=self.e, h_safe=self.h_safe, w=w, terrain_ortho=self.terrain_ortho(alt, w, relief),
                    rel_effect=float(abs(dz) / max(alt, 1.0)), rel_risk=float(self.e / max(alt, 1.0)))


def footprint_relief(dem, lat, lon, alt, fx, width, height, n=9):
    """p95 - p5 of DEM heights over the photo's nadir footprint (n x n samples). None if outside the DEM."""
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
    """ppt DemGate with an explicit altitude ramp (h_off -> h_full, metres above take-off).

    Both None -> behaves exactly like DemGate (h_safe = e / tol, full from 2 * h_safe).
    Only h_off given -> full from 2 * h_off.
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
