# code/

`run` is a placeholder for the `serve` protocol (`kit/interface/SPEC.md`,
section 3). It prints `READY`, then answers `RESULT,<filename>,no_match,,,`
for every metadata row on stdin, and exits 0 when stdin closes. Logs go to
stderr.

To plug in a solution, replace only `load()` (once, before `READY`) and
`localize_one(image_path, meta, state)` (return `(lat, lon, confidence)` or
`None`) in `run`. Parsing, flushing, and error handling stay as they are.

There is no `preprocess` here: SPEC.md section 4 makes it optional, so add
`code/preprocess` only when the solution needs it.
