# Changes to the finalised preprocessing (everything else is byte-identical to the delivered folder)

1. `dem_block.py`: `invert_map(..., tol=INVERT_TOL_PX)` with `INVERT_TOL_PX = 0.05` (was procmap's default 0.01).
   With OpenCV 4.x (the D environment uses 4.10) only 25 % of sensor pixels pass at 0.01 px and the ortho comes out
   ~1 % valid on every real frame (measured on Dahisar and Pokaran frames, both branches). At 0.05 px 98 % pass on
   OpenCV 4.10 and 5.x alike. Approved by the user on 5 Dec 2026.
2. `main.py`: `Preprocessor.process(raw16, meta, window=None, gsd=None, anchor=None)` passes the three optional
   arguments to `DemBlock.process` so a pipeline can ask for its own output grid (D's 320 x 320 window) and DEM anchor
   (the search centre). With the defaults (None) the result is unchanged.
