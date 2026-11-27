"""Image preprocessing chain (runs per frame).

    thermal_prep.py    devignette + destripe + Restormer denoiser (weights in models/preprocessing)
    restormer_arch.py  1-channel Restormer network definition
    camera.py          camera model (pinhole / fisheye), Brown lens distortion
    geometry.py        rotations, pixel <-> ground
    rectify.py         warp to a north-up, metric, top-down image (undistort + resolution match)
    dem.py             ground height from GeoTIFF elevation tiles (needs rasterio)
    dem_block.py       step 4: DEM gate + terrain ortho for one frame
    dem_gate.py        standalone copy of the DEM gate rules (not imported by dem_block)
"""
