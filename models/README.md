# models/

Weights and other large files for development. The contents are gitignored
(too large, not source); keep them backed up outside this repo and note where
each file came from for the technical report (every public pretrained model
and dataset, with its licence, must be declared).

The final containers must be self-contained: weights go inside the image
before submission. Nothing is downloaded at run time (offline rule).

No TensorRT engines here. Engines are tied to the GPU and TensorRT version, so
each container builds its own from the shared artefacts before the first image
is processed.
