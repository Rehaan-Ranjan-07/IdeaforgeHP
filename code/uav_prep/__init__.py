"""UAV-image preprocessing for the low-altitude pipeline (alt < 1000 m): one frame -> north-up query.

uav_query: lens model, tilt, nadir rectification, TAD rescale, 256 px query. prep_v2: the newer orthorectification
(thermal cleanup, MaDCoW, DEM height gate). Nothing here may import a GPU library at module import time (see
code/retrieval/__init__.py): cv2, torch and rasterio imports live inside the functions that need them.
"""
