"""Ground height from public elevation tiles: the vendored DEM class (third_party/newprep/dem/ppt/dem.py), byte for byte the same as the high-altitude
package's own copy, loaded by uav_prep.newprep_dem instead of being copied a second time."""
from uav_prep.newprep_dem import DEM

__all__ = ["DEM"]
