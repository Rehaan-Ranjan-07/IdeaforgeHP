"""PPT: Perspective Projection Transformation from UAV metadata.

Core modules (numpy + OpenCV only, safe for the Jetson container):
    camera.py    camera model (pinhole or fisheye), project / unproject
    geometry.py  rotations, mount adapters, pixel <-> ground
    rectify.py   warp a frame to a north-up, metric, top-down "PPT image"

Validation tooling (heavier dependencies):
    geo.py, io_dji.py, match.py, calib.py, synth.py, scoring.py, pipeline.py
"""
