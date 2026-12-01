p1_submission  -  Pipeline 1 (unified, all altitudes): code/ + models/ + docs/   (what the organisers' freeze tool takes)
==============================================================================================================
code/    run (serve), preprocess, constants.json, geoloc/, mapprep/, rule/, requirements/
models/  samf/ configA/ thermal/ torch/ minima/ dem/(empty until the region is released)
docs/    README_FOR_IMAGE_BUILDER.md (start here), DECLARATIONS.md, PLATFORM_DIFFERENCES.md, PREPROCESS_README.md, DECISIONS.md, THIRD_PARTY.txt, licenses/
MANIFEST.sha256 lists every file: check it after extracting.

This zip contains NO map, tiles, pyramid or embeddings (those are built from the released map by code/preprocess, on the organisers' server).
For fast testing on the Jetson there is a separate DATA BUNDLE (map + prebuilt tiles/embeddings/pyramid/whitening + frames + harness).
Status: validated on x86_64 Windows only; nothing has run on aarch64 / JetPack yet. See docs/PLATFORM_DIFFERENCES.md.
