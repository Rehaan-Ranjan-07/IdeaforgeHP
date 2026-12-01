# Golden files of the high-altitude code

Pinned outputs of the high-altitude code (`code/pipelines/high_alt`, alt >= 500 m) for fixed, seeded inputs. `tests/golden_test_high_alt.py` runs the
same inputs through the code in this repository and compares: exact for integers, strings and booleans, `numpy.isclose` (rtol 1e-5, atol 1e-6) for
floats; the files that run the whole Locator (`locate_*`, `tiles`) use rtol 1e-4, atol 3e-4 because the code itself rounds some columns (scores to 4
decimals, degrees to 7).

These tolerances hold on x86_64, where the goldens were made and where CI runs. On aarch64 (the Jetson Orin NX) OpenCV's SIMD paths and the
FFT/BLAS round differently, and the float telemetry of `cfog`, `locate_*` and `tiles` drifts in its last kept digit (measured on the Orin:
tile-vote offsets rounded to 0.1 m flip by 0.1, 3-decimal scores move by up to 0.008, CFOG/MIND channel means near zero by about 3e-6, crop and
re-check distances by a few cm). Off x86_64 those cases compare floats with rtol 1e-2, atol 0.15 (`CROSS_PLATFORM` in `tests/goldenlib_high.py`).
Integers, strings and booleans (answer, refusal, stage, deciding rule, counts) stay exact on every platform. The library versions in
`requirements-ci.txt` match the Jetson image (`docker/jetson/requirements.txt`; rasterio 1.4.3 has no aarch64 wheel). The goldens were produced
with pyproj 3.6.1 and rasterio 1.4.3.

The inputs and the functions that are run live in `tests/goldenlib_high.py` (`case_*` functions, all seeded with `numpy.random.default_rng`). CPU
only: numpy, OpenCV, scipy, pyproj and rasterio (pinned in `requirements-ci.txt`); nothing that needs torch, weights, a GPU, the real map or real
frames. Maps and DEM tiles are tiny synthetic GeoTIFFs written to a temporary folder. The whole per-frame Locator runs on the CPU on a synthetic 2 km
scene (the coarse search takes its CPU path when there is no CUDA: the same maths, slower).

## Provenance

Every file here was produced from the ORIGINAL high-altitude source package (`ideaforge_sobel3_tile_cache_sigma`, its `code/ppt/**`), not from this
repository. The original `ppt` package was copied to a scratch folder as `pipelines/high_alt/ppt` (so that the same case code imports it under the
name the repository uses) and `tests/goldenlib_high.py` was run against it under `python -I`, with Python 3.10.22, numpy 1.26.4,
opencv-python-headless 4.10.0.84, scipy 1.13.1, pyproj 3.6.1, rasterio 1.4.3 (the pins of `requirements-ci.txt`). The synthetic frames are rendered
by `tests/high_alt/_synth.py`, a test helper identical to the original `tests/_synth.py` except for the import path (sha256 of the original
`1a1fa3a8f1043840f800a2f61087f4be28356a374b921ae208397ed95c0de6e9`). Running `scripts/update_golden.py` on the code of this repository afterwards
rewrote byte-identical files: the evidence that moving the package changed no behaviour. The one place where the repository differs from the original
on purpose is the file layout of the map cache (see below); the functions behave the same.

| golden | what it pins | original file (sha256 of the original, CRLF as shipped) |
|---|---|---|
| constants.json | every setting that decides answers: tile grid 3 x 3, tile fraction 0.5, tile window 4 sigma, tile tolerance 2 sigma, re-check 8 sigma, precise check 2 sigma, crop limit 3 sigma, turn lists, margins, the Locator's defaults and the settings it derives (fallback gate 2/9, fallback score bar 0.1, precise-score bar, coarse / fine / near settings), the default arguments of the functions that decide answers, refusal thresholds, scoring bands, fast flag names | search/tiles.py `c2f1515b92dd723379b390b0bb07038381cd42da3c1f4f62acc51c25577406cf`, search/area.py `259b433a2e96a8b632b037b15a0a7b78e43fca061668dac62df96114ca2bfb06`, search/locate.py `7e3ee9af792c9738027cc2dc246fbea392dc9dcdf3fe7bfa2af6b6f17eb6fc32`, search/reject.py `41fc9ef16d171e1374d9306dbf69834a9cb6f05c4a5276cb41b7845debe2828a`, scoring.py `59cfcc48a777dd230db809451e79c6049cf0228ab04049b33daa1292ffa46053`, fast.py `a9a26e3a67dfa01350a8768baa5c4224805296223ceefc46b584c4ac95aae24c`, matching/dense.py `9914a1fcef458a6d3fb23c695882e9d486fb1ce48587a8fb7045f78a7c316531` |
| scoring.json | `ps_sigma` (GSD from altitude and focal length), `ps_points` at and around every band edge (1 / 2 / 4 / 8 sigma, NaN, inf), `accuracy_score`, `error_m` | scoring.py (above) |
| reject.json | the refusal rule: `coarse_stat`, `threshold`, `refuse` (the 4/9 tile bar at 4/9 +- 1e-9, NaN), `decide`, bad rule names | search/reject.py (above) |
| fast.json | `parse` of flag strings (`all`, `exact`, `-flag`, opt-in flags, errors), `set_flags`, `tag` | fast.py (above) |
| area_helpers.json | height sweep factor f(T) = (T + 273.15) / (288.15 - 0.0065 z), `scale_bands`, coarse peak picking `top_peaks`, the re-check decision table `recheck_decision`, `shrink`, `_gauss1d`, CPU `features` | search/area.py, search/locate.py (above) |
| cfog.json | CFOG Sobel-3 and Sobel-5 descriptors (masks, orientations, colour, empty mask), derivative kernels, `fast_len`, MIND / LSS / phase congruency descriptors | matching/dense.py, matching/descriptors.py `82366c4b38c161f0615e577e4734e9e01c20a94b1d423f705f98e7c2a955f30b` |
| dense.json | dense matching on a seeded scene with a known shift and turn: `match_translation` (sub-pixel peak, second peak, ratio), `RefFFT`, `match_dense` grid and coarse-to-fine walk, `_c2f_order`, crop test, block matches, block vote | matching/dense.py, matching/descriptors.py (above) |
| photo.json | camera models (pinhole, radial-tangential, fisheye) project / unproject, `camera_from_meta`, attitude rotations and the problem-statement mounting, pixel / ground mapping, `Window`, footprint, `rectify`, pose refinement `refine_pose` on synthetic correspondences | photo/camera.py `fd135f5fd357aa0111590677688306ab829827014e7d02265bf49684fae10f63`, photo/geometry.py `79c85ed22c1aebd206cccb4d4354d129bc400ddeb3fc4181292d9ad9805a4fdd`, photo/rectify.py `9e37eb27eb9e898a826d894a05e023ce7cfa9645945a2148678edadfd2e85eb2`, photo/refine.py `dc5522a2131ff15a7d8ba00370455a2a06f6a5e91277199af93dd8536030d842` |
| geo.json | `LocalFrame` (north / east <-> latitude / longitude), UTM zone, map reading on a tiny GeoTIFF (several window sizes, off-map, 3 bands, two files as one map) | maps/geo.py `bcfd5f3f341a6f32c38fe0ce16c4a781e8b6d2eabe1c91eb17dafb8f53fafb6e` (the repository's copy moves `visible_bands` to `map_prep/highalt_bands.py`, same function) |
| map_cache.json | the pre-shrunk map copies of a tiny GeoTIFF (x2 / x4 / x8 arrays, sizes, pixel sizes, manifest fields without hashes), `_block_mean` | maps/cache.py `dd3c51d4f7d901a42d715f622cfb7f8386c7ea2d421ee91678545116a265ad36` (the original wrote the copies beside the map, the repository writes them below the preprocess folder: only the destination differs) |
| dem.json | elevation tile lookup (bilinear, outside = NaN), `DemGate` weights for DSM / DTM / overrides, `from_calib`, `RampDemGate` ramps (the production setting 400 -> 800 m, one-sided and narrow ramps) | maps/dem.py `1915dad9ca6edaf8aa4c1487175745ba271c1161286f5067c8eacecf7d930faf`, maps/dem_gate.py `0a842902a3969ebec72ecea03ab47681d304cf43e3725b6b93be57398356f756` (the repository loads the vendored `third_party/newprep/dem/ppt` files and adds `RampDemGate` unchanged) |
| tiles.json | the tile vote on its own: the 9 votes at the true place, 5 m and 40 m off, windows, `answer_consensus` (true, anchored, wrong place, tolerance 1 sigma, height limit), `coarse_consensus` | search/tiles.py (above), search/pipeline.py `65a82c37bbc1ac21391d81a7fd6d098b5153110fc67856666e954d2dacb11d4b` |
| flat_cache.json | the per-photo frame cache: hit, miss, other frame, other scale, reset | search/pipeline.py (above) |
| locate_plain.json | the whole Locator on the synthetic scene, validated settings (`all,cand_fallback,fallback_quick_vote`, tile rule, 5 temperatures): status, position (metres from the search centre), scores, tile consensus, every precise-search window in metres (re-check 8 sigma, precise check 2 sigma, sweep 2 sigma, tile window 4 sigma) | search/locate.py, search/area.py, search/tiles.py, search/pipeline.py (above) |
| locate_noflags.json | the same scene without any fast flag (the original code path) and two temperatures | same |
| locate_refused.json | a refusal forced by a tile bar above 1: the coarse ranks 2..4 are tried, each logged with its quick vote, sweep and result | same |
| locate_dem.json | a DEM tile and the DEM gate on (`RampDemGate` 400 -> 800 m, height from the terrain, terrain in the tilt refinement), take-off height in the metadata | same |
| scripted_recheck.json | the +-8 sigma re-check with the matching scripted: where the best spot lands (in sigma), its score and crop spread decide confirmed / kept / moved / failed (near = max(2 sigma, 3 sigma)) | search/area.py (above) |
| scripted_fallback.json | one fallback candidate with the votes scripted at the exact boundaries: quick vote gate 2/9, tile bar 4/9 (or the fallback bar), precise score bar 0.10, same-place test at 2 sigma | search/locate.py (above) |
| scripted_sweep.json | the height sweep with the scores scripted: first maximum wins, failed temperatures, hill-climb order, turn narrowing, anchor | search/locate.py (above) |
| scripted_refine.json | accepting the tilt refinement with the fit scripted: rms < 0.7 x fixed rms, tilt change <= 4 deg, converged, at least 15 blocks | search/pipeline.py (above) |
| scripted_area_fine.json | the fine stage for coarse rank 1 with the matching scripted: windows 2 sigma / 8 sigma, a failed precise check keeps the coarse peak, a candidate below the ground is dropped, the refinement is taken only within 2 sigma | search/area.py (above) |
| scripted_height_fn.json | the flying height from a synthetic DEM: altitude + take-off - ground, or with the DEM gate altitude - w x dz with the 400 -> 800 m ramp, missing take-off height, no DEM | search/locate.py, maps/dem_gate.py (above) |
| locate_no_match.json | a frame of white noise: refused by the tile vote with 3 of 7 tiles agreeing, just under the 4/9 bar | same |

Seeds: see each `case_*` function (3, 4, 5, 7, 9, 61, 71, 81, 91, 101, 111, 121, 131, 132, ...). Scenes: a 2000 x 2000 px, 1 m synthetic aerial
texture (`_synth.make_texture`), a 320 x 256 px pinhole camera (f = 400 px), altitude 600 m above take-off, attitude (40, 3, -2) deg, search radius
500 m, `max_px` 1200 for the coarse search.

Observed on the way, and pinned as it is (not changed by this PR): `Window.A` refers to an `ortho_matrix` that does not exist (the property is never
used), so it is left out of `photo.json`; on a frame that is pure white noise the answer is refused, but on smoothly blurred noise the vote can agree
(see the `locate_no_match` choice), which is the known limit of a vote on texture-poor frames.

## Changing them

Only for an intended behaviour change: `python scripts/update_golden.py --accept-behaviour-change` (it also rewrites the low-altitude goldens),
review the diff, and justify each changed file in the PR. Total size must stay under 2 MB (checked by the tests).
