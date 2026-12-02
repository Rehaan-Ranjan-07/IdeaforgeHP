"""Map preparation. Two pipelines, two sets of files:

    low-altitude (alt < 1000 m): q00_pyramid, q02_tiles, run_with_configA, learn_whiten (+ paths, sat_tiles, gpu_prep): shrunk map copies, tile banks
        (SAMF and Config A), PCA whitening. paths.py holds their shared paths and map helpers.
    high-altitude (alt >= 1000 m): highalt_*.py: the 0.56 m base copy of each map, the hashed x2 / x4 / x8 copies the pipeline reads, and maps.json
        (highalt_prep is the step; highalt_base_map, highalt_map_cache and highalt_bands are its parts). Output under preprocess/highalt/ only.

Run the scripts as modules from code/ (python -m map_prep.q02_tiles); code/preprocess does that.
"""
