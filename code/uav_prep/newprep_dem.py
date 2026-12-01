"""The DEM pieces of third_party/newprep/dem (DEM, DemGate) and RampDemGate, the one thing the high-altitude pipeline adds to them.

third_party/newprep/dem/ppt is a package called `ppt` that uav_prep.prep_v2 puts on sys.path for dem_block. This module loads the two files
it needs by path (the way prep_v2 loads nadir.py), so they do not depend on sys.path or collide with any other package called ppt, and they are
used exactly as vendored: not edited, not copied. RampDemGate below is the source package's class, unchanged: DemGate with an explicit
altitude ramp (h_off -> h_full) instead of the e / tol rule.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass

import numpy as np

from common import config

NEWPREP = os.path.join(config.THIRD_PARTY, "newprep")


def load_vendored(name, relpath):
    """A file of third_party/newprep loaded by path under a module name of its own (the module already loaded under that name is reused).
    uav_prep.prep_v2 loads nadir.py the same way, under the name "newprep_nadir"."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(NEWPREP, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses look the class's module up here
    spec.loader.exec_module(mod)
    return mod


_gate = load_vendored("newprep_dem_gate", "dem/ppt/dem_gate.py")
DemGate = _gate.DemGate
DEM = load_vendored("newprep_dem_dem", "dem/ppt/dem.py").DEM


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
