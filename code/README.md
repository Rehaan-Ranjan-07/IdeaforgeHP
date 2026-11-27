# code/

`run` implements the `serve` protocol (`kit/interface/SPEC.md`, section 3).
It prints `READY`, then answers one `RESULT` line for every metadata row on
stdin, and exits 0 when stdin closes. Logs go to stderr. Until the matcher is
written, every answer is `RESULT,<filename>,no_match,,,`.

To plug in a solution, replace only `load()` (once, before `READY`) and
`localize_one(image_path, meta, state)` (return `(lat, lon, confidence)` or
`None`) in `run`. Parsing, flushing, and error handling stay as they are.

There is no `preprocess` here: SPEC.md section 4 makes it optional, so add
`code/preprocess` only when the solution needs it.

## Preprocessing in `run`

`load()` builds the chain from `code/preprocessing/` (thermal denoiser, then the DEM block) and warms
it up on a dummy frame, so start-up pays for CUDA initialisation and the first image does not.
`localize_one()` runs it on each image and logs the stage times to stderr. The matcher is not written
yet, so the answer is still `no_match`.

Read from `/data/models` (read-only, offline):

| Path | Content |
|---|---|
| `preprocessing/restormer_thermal_merged.pth`, `preprocessing/camera_maps.npz` | denoiser weights and sensor maps |
| `dem/*.tif` | Copernicus GLO-30 elevation tiles (1x1 degree). Outside the tiles, or with no tiles, the metadata altitude is used |

If the chain cannot be built, `load()` logs the error to stderr and every image is answered
`no_match`. Development overrides: `MODELS_DIR`, `IMAGES_DIR`.
