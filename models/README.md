# models/

Weights and other large files for development. The contents are gitignored
(too large, not source); keep them backed up outside this repo and note where
each file came from for the technical report (every public pretrained model
and dataset, with its licence, must be declared).

At run time this folder is mounted read-only at `/data/models` (during both
`preprocess` and `serve`); it is not baked into the image. Nothing is
downloaded at run time (offline rule). Public data such as a DEM is
downloaded beforehand, cropped to the released region and shipped with the
model files; it counts toward the storage tie-breaker and is declared in the
report.

TensorRT engines are never committed. Engines are tied to the GPU and the
TensorRT version. Prebuilt engines for the Jetson Orin NX (L4T R36.4,
TensorRT 10.3) may be shipped here at our own risk, but `serve` must always
keep a fallback that builds the engine into `/tmp` during start-up (READY
within 10 minutes, untimed). The GPU server builds its own.
