"""PPT: thermal-UAV geo-localisation built on Perspective Projection Transformation ("flattening") from UAV metadata,
CFOG (Sobel 5x5) matching, top-K coarse candidates and the relative-gap refusal rule.

Subpackages (import the module you need, e.g. `from pipelines.high_alt.ppt.search.locate import Locator`):
    photo/     the drone photo: camera model, rotations and mounting, flattening, pose refinement
               camera.py, geometry.py, rectify.py, refine.py
    maps/      the reference map: rasters and lat/lon frames, DEM, relief correction (map preparation only)
               geo.py, dem.py, relief.py
    matching/  photo <-> map matching: CFOG features and the FFT whole-picture search
               dense.py
    search/    localisation: precise window search (pipeline), whole-area search (area), refusal rule (reject),
               the one-call Locator (locate)
               pipeline.py, area.py, reject.py, locate.py
Top level: scoring.py (problem-statement points), device.py (GPU/CPU choice).
"""
