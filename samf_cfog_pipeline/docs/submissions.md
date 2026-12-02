# Submission log

One row per freeze. `scripts/freeze.sh` appends to this table; do not edit
rows by hand. Tag the commit that each freeze was built from:

    git tag -a freeze-<YYYYmmdd-HHMM> -m "freeze <value> (team <id>)"

The freeze value is the sha256 of `frozen/freeze.json`. It is the thing we
submit before the deadline, and `frozen/` is the thing we hand over.
`frozen/` cannot be remade: a rebuilt image gets a different digest, because
Docker records build times. Back it up to a second disk before anything else.

Verify a freeze at any time:

    python3 kit/tools/freeze.py . --check <freeze value>

| UTC | team | commit | image | storage | freeze value |
|---|---|---|---|---|---|
| 2026-11-09T13:03Z | TEAMCODE | 1c72fbc | idea4g:dev2 | image_above_base 1.28 GB, code 0.00 GB, models 0.11 GB, preprocess 0.00 GB, total 1.39 GB | 943fe122a55b0ec61c92a5d607502101b2bc0dc600763dd8df2e1dfa36485ea6 |
| 2026-11-09T20:14Z | 5624 | a256163 | idea4g:dev2 | image_above_base 1.28 GB, code 0.00 GB, models 0.87 GB, preprocess 0.00 GB, total 2.16 GB | baf7f58e64645f852b1e90d1040bf690ef88a4531328f9d46ae43c700e5f10e4 |
| 2026-11-09T20:16Z | 5624 | f72e00a | idea4g:dev2 | image_above_base 1.28 GB, code 0.00 GB, models 0.11 GB, preprocess 0.00 GB, total 1.39 GB | 700d67fa31ab2d6e1f235f85b9a1b9f688f061472722584be2077e29c69bc317 |
| 2026-11-10T04:30Z | 5624 | 1f18cb0 | idea4g:dev2 | image_above_base 1.28 GB, code 0.00 GB, models 0.11 GB, preprocess 4.48 GB, total 5.87 GB | 10706deb92468056e9df7674c7301d5b8f6cad7de9ae81e2811276d6ab1811b3 |
