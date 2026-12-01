"""DEM 2 height gate: the vendored DemGate (third_party/newprep/dem/ppt/dem_gate.py) and RampDemGate, the altitude-ramp subclass the high-altitude
package adds. Both live in uav_prep.newprep_dem (one DemGate, loaded from the vendored file; RampDemGate is the only addition)."""
from uav_prep.newprep_dem import DemGate, RampDemGate

__all__ = ["DemGate", "RampDemGate"]
