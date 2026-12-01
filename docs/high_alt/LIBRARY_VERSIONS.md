# High-altitude pipeline: library versions

The method package (`ideaforge_sobel3_tile_fast`) was developed and scored with Python 3.11, numpy 2.4.6, OpenCV 5.0.0.93, scipy 1.17.1, pandas 3.1.1,
rasterio 1.4.4, pyproj 3.7.2 and torch 2.14.1. The Jetson image has Python 3.10, numpy 1.26.4, OpenCV 4.10.0.84, scipy 1.13.1, rasterio 1.4.4
(CI: 1.4.4 as well), pyproj 3.7.1 and torch 2.8.0 (JetPack wheel; `docker/jetson`). The accuracy figures of the package were therefore measured on a
different stack from the one that is submitted. This note says where the two behave differently.

## Which calls matter

`code/pipelines/high_alt` calls these library functions on image or geometry data (everything else is plain Python):

- OpenCV: `remap`, `warpAffine`, `resize` (`INTER_AREA`, `INTER_LINEAR`, `INTER_NEAREST`), `GaussianBlur`, `Sobel`, `sepFilter2D`, `getDerivKernels`,
  `blur`, `boxFilter`, `erode`, `copyMakeBorder`, `getRotationMatrix2D`, `invertAffineTransform`, `cvtColor`, `imread`, `fisheye`.
- numpy: `percentile`, `fft.fftfreq`, `linalg.norm` / `inv`.
- scipy: `fft` (`rfft2`, `irfft2`, used on the CPU path), `optimize.least_squares` (pose refinement).
- torch (the GPU path): `fft.rfft2` / `irfft2` / `rfft` / `fft`, `nn.functional.conv2d` / `avg_pool2d`, `nanquantile`.
- pandas is not used by `code/pipelines/high_alt` (the package's own scripts use it; they are not in the repository; two vendored files under `third_party/newprep` import it).

## Measured: the same input through both stacks

`python scripts/highalt_lib_check.py save OUT.npz` runs one seeded input through the OpenCV / numpy / scipy calls above, `diff A.npz B.npz` compares two
runs. Jetson stack (OpenCV 4.10.0, numpy 1.26.4, scipy 1.13.1) against package stack (OpenCV 5.0.0, numpy 2.4.6, scipy 1.17.1), x86_64, CPU:

| call | max abs difference | note |
|---|---|---|
| `remap` INTER_LINEAR, uint16 image | 528 of 65535 (mean 4.5) | **differs**: OpenCV 4.10 interpolates integer images in fixed point (1/32 px steps), OpenCV 5 does not |
| `warpAffine` INTER_LINEAR, uint16 | 272 (mean 4.0) | the same cause |
| `remap` INTER_LINEAR, uint8 | 3 (mean 0.02) | the same cause |
| `remap` INTER_LINEAR, float32 | 5e-4 on a range of 0.2 | float interpolation: rounding only |
| `warpAffine`, float32 | 5e-3 on a range of 0.6 | rounding only |
| `remap` INTER_NEAREST; `resize` (AREA, LINEAR; uint8, uint16, float32); `GaussianBlur`; `Sobel`; `sepFilter2D`; `blur`; `boxFilter`; `erode`; `copyMakeBorder`; `getRotationMatrix2D`; `np.percentile`; `np.fft.fftfreq`; `scipy.fft` rfft2 / irfft2 | 0 | identical |
| `scipy.optimize.least_squares` | 1e-24 | identical |

So the only real difference is bilinear interpolation of **integer** images. It is the one that PR 78 met in `nadir.invert_map` (a round-trip tolerance
of 0.01 px cannot be reached with fixed-point interpolation; the code passes 0.05 px). In the pipeline it shows where an integer frame or map window is
resampled (`photo/rectify.py`, `maps/geo.py` window reads): the flattened frame differs by a few counts in 65535 on average and by up to about 0.8 % at
the steepest edges.

## Measured: the whole Locator

`tests/golden_test_high_alt.py` runs the Locator on a synthetic 2 km scene on the CPU. Run in the package stack, the cases that decide an answer
(`locate_plain`, `locate_noflags`, `locate_dem`, `locate_refused`, `locate_no_match`) give **the same status, deciding rule, tile consensus and height
temperature** as the goldens of the Jetson stack, and the answer position differs by at most 0.02 m (the scene answers within about 1.5 m of the true
position in both). The goldens that hold pixel values (`photo`, `dense`, `cfog`, `geo`, `tiles`) fail in the package stack at the digits quoted above;
nothing that is a decision, a count or a string changes except one telemetry integer of the refused noise frame (`refine_n_blocks`).

## Not covered

- torch: the GPU path (`coarse_gpu`, CUDA FFT, `conv2d`, `nanquantile`) is not run here, and torch 2.8 (Jetson) against 2.14 (package) was not compared.
  The coarse search only takes the torch path with CUDA. This needs the Orin NX.
- Real frames, the real map and the Restormer / MaDCoW preprocessing (needs the weights). The 12-frame `equiv_subset_12.csv` of the package is the
  right check for these: run it on the Jetson and compare with the package's reference answers.
- aarch64: the goldens already allow for its float drift (`tests/golden/highalt/README.md`).

## Consequence

Nothing in the code needs to change for the Jetson stack: the pipeline's decisions do not depend on which of the two stacks runs it, on the synthetic
scene. The scores quoted from the package (0.847 on Rajasthan 290) come from OpenCV 5; on OpenCV 4.10 expect small differences from the integer
interpolation, to be confirmed on the Jetson.
