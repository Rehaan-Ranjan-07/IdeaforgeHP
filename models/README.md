# models/

Weights and other large files. The harness mounts this folder read-only at
`/data/models`, and `kit/tools/freeze.py` freezes it with `code/` and
`preprocess/`. It is optional — weights can also live in `code/` or in the
team image — but keeping them here means a weights change needs no image
rebuild.

The contents are gitignored (they are large and they are not source). Keep
them backed up somewhere that is not this repo, and record in
`docs/decisions.md` where each file came from.

The team image sets `HF_HOME=/data/models/hf` and
`TORCH_HOME=/data/models/torch`, so a cache downloaded during development
can be copied in here unchanged.

**Nothing is downloaded at run time: the evaluation runs with
`--network none`.** Everything a model needs must be in this folder, in
`code/`, in `preprocess/` or in the image, before the freeze.

**No TensorRT engines here.** An engine built on a different GPU or
TensorRT version does not load, so engines are built during the `serve`
start-up, into `/tmp`.
