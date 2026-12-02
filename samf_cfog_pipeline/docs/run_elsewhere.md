# Running the evaluation on someone else's machine

`frozen/` is the whole submission. It needs no rebuild and no base image: the
team image travels inside `image.tar`, and `code/` + `models/` travel inside
`solution.tar`. The harness loads both itself.

## What to send

| Item | Size | Where it comes from |
|---|---|---|
| `frozen/` (`image.tar`, `solution.tar`, `freeze.json`) | **2.8 GB** | copy from us |
| The repo (for `kit/`) | ~1 MB | `git clone` — the bulk of `kit/base` is gitignored and not needed |
| Map GeoTIFFs | 22 GB | the organisers' download; do not redistribute |
| Development set (images + `metadata.csv`) | 126 MB | the organisers' download; do not redistribute |

The map and the frames are competition data. The guidelines forbid putting
them in a submission, and they should stay inside the team.

## Verify the copy arrived intact

The freeze value **is** the integrity check — it is the sha256 of
`freeze.json`, which in turn records the image digest and the solution hash.

```bash
cd <their repo>
python3 kit/tools/freeze.py . --check 10706deb92468056e9df7674c7301d5b8f6cad7de9ae81e2811276d6ab1811b3
# must print: FREEZE OK: 10706deb...
```

If that passes, the transfer is byte-correct. If it fails, re-copy; do not
"fix" anything inside `frozen/`.

## On an x86 PC (what most of the team has)

The team image is arm64, so it runs emulated. Once per boot:

```bash
docker run --privileged --rm tonistiigi/binfmt --install arm64
```

Then:

```bash
python3 kit/harness/evaluate.py \
    --submission . \
    --freeze-value 10706deb92468056e9df7674c7301d5b8f6cad7de9ae81e2811276d6ab1811b3 \
    --map <map dir> --dataset <dataset dir> \
    --out runs/$(date +%Y%m%d_%H%M%S) \
    --platform linux/arm64 --cpu
```

Expect **about 25 s per image** — roughly 3.5 hours for the 500-frame
development set. Emulation costs about 36x; the same frames take 0.7 s
natively. No GPU is used: CUDA cannot initialise under QEMU, so the dense
matcher takes its scipy CPU path. A faster GPU on their machine changes
nothing here.

Add `--limit 50` for a quick smoke test (about 20 minutes).

## On a Jetson Orin NX 16 GB (what we actually want)

No emulation flags, and set the evaluation power mode first:

```bash
sudo nvpmodel -m 2        # 15 W; the harness refuses any other mode
python3 kit/harness/evaluate.py \
    --submission . \
    --freeze-value 10706deb92468056e9df7674c7301d5b8f6cad7de9ae81e2811276d6ab1811b3 \
    --map <map dir> --dataset <dataset dir> \
    --out runs/orin_$(date +%Y%m%d_%H%M%S)
```

This is the run worth having. It is the only way to get the power and energy
columns of `runtime_profile.csv` and the idle figures in `summary.json`:
they come from the Jetson's INA3221 VDD_IN rail and exist on no other
machine. Send back the whole `runs/<...>` folder.

## What they get

`results.csv`, `score.json`, `runtime_profile.csv`, `summary.json`,
`timing.csv` and `serve.stderr.log`. Copy them into `evidence/` **unchanged**
— the guidelines say so explicitly, including the late-answer rows.

## Things that will bite

- **Do not rebuild the image.** `freeze.json` records digest
  `sha256:b77aa4d4...`. A rebuild produces a different digest and the freeze
  can never be reproduced. Nobody needs to build anything to run this.
- **An x86 run is not a Jetson run.** Declare the machine. Latency, memory,
  power and energy do not transfer.
- **Some answers will be late under emulation.** Per-image compute is 23-26 s
  against a 30 s limit, so a few frames tip over and score `no_match`. That is
  the emulator, not the method; the native accuracy is 0.959.
- `--submission` needs about 6 GB of free disk for the loaded image.
