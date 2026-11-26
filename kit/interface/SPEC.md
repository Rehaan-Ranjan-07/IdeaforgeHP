# Submission interface (draft v2)

This file is the contract between your solution and the evaluation.
`harness/evaluate.py`, `interface/validate_output.py` and `tools/freeze.py`
implement it. If one of these tools disagrees with this file, this file
is correct.

**Summary:**
- You give us one image (your environment) and some folders.
- We start `/data/code/run serve`.
- We show it one UAV image at a time, with one line of metadata.
- It answers each image with one line.

You can use any programming language.

## 1. Folders

| Folder | Who fills it | Path in the container | Required | During `preprocess` | During `serve` |
|---|---|---|---|---|---|
| `map/` | Organizers | `/data/map` | — | read-only | read-only |
| `dataset/` | Organizers | `/data/dataset` | — | not mounted | read-only, **current image only** |
| `code/` | You | `/data/code` | **yes** | read-only | read-only |
| `models/` | You | `/data/models` | no | read-only | read-only |
| `preprocess/` | your `code/preprocess` | `/data/preprocess` | no | **writable** | read-only |

### Your folders
- **`code/`** holds your solution. It must contain an executable file
  named `run`, the entry point. You can use any language: a script with
  a shebang line (`#!/usr/bin/env python3`, `#!/bin/sh`, and more) or a
  compiled binary.
- **`models/`** holds weights and other large files. This folder is
  optional. You can also put these files in `code/` or in your team image.
- **`preprocess/`** holds the data that your optional preprocessing step
  makes from the map (section 4). You choose the format. Examples are
  indexes, descriptors, map crops, and weights that you fine-tune on the
  map.

### Our folders
**`map/`** holds the satellite reference: GeoTIFF files with an embedded
georeference. The final map is Cartosat-3 panchromatic, at approximately
0.28 m GSD, with 11-bit values in a 16-bit GeoTIFF. These details are
tentative.

**`dataset/`** holds the UAV images:

```
dataset/
  images/<uuid>.png     16-bit grayscale PNG, 320x256, raw from the camera.
                        Lens distortion is not removed (see cam_k1-k3, cam_p1-p2).
  metadata.csv          one row per image (interface/metadata.schema.json)
```

**Development set and evaluation set**
- The development set includes the ground truth in `metadata.csv`
  (`lat_gtruth`, `lon_gtruth`). The harness uses it to score your runs.
- The evaluation set is not released. It has the same format, without
  the ground-truth columns.

### Your team image
Build your team image `FROM` the published base image, which you load
from the tar that we give you (`docs/platform.md`). Put only your
environment in it: libraries and system packages. We ignore the
`ENTRYPOINT` and `CMD` of your team image.

Rebuild the image only when your dependencies change. Changes to `code/`
and `models/` need no rebuild. `starter/Dockerfile` is an optional example
with PyTorch and OpenCV.

## 2. How a run works

`preprocess` and `serve` each run in a **new container**. One `serve`
container answers all the images, unless it is restarted (section 3).
All containers use these flags:

```
--network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --runtime nvidia
```

- **No network.** You cannot download files.
- **Read-only.** During `serve`, the root file system and all `/data`
  folders are read-only.
- **Scratch space.** `/tmp` is the location for temporary files. It has
  8 GB, it is in memory, and it is executable. It uses the same 16 GB of
  memory as your solution. Its contents are lost when the container stops. Library caches under `~` also go to `/tmp`,
  because `HOME=/tmp`.
- **Memory.** 16 GB, shared between the CPU and the GPU (Jetson Orin NX).
- **Power.** 15 W mode.
- **Page cache.** We drop the page cache before `serve` starts.

## 3. The `serve` protocol

```
/data/code/run serve
```

1. **Start-up.** Load all the data that you need: models,
   `/data/preprocess`, map tiles. Then print one line, `READY`, to stdout.
   The start-up is **not timed**, but it must be completed in **10
   minutes** or less (TBD). If you use TensorRT, build the engines during
   the start-up, under `/tmp`. An engine built on a different GPU or
   TensorRT version does not load.
2. **Header.** The first line on stdin is the CSV header of the metadata.
   It has the `metadata.csv` columns without `lat_gtruth` and
   `lon_gtruth`. **`filename` is always the first column.**
3. **One image at a time.** Each line after the header is the metadata
   row of one image, in CSV. When the line arrives, the image is at
   `/data/dataset/images/<filename>`. It is the only image in that folder.
   Read the header and the rows with a CSV parser (for example, Python
   `csv`), not with a split on commas. Values can be in quotes.
4. **Answer.** For each row, print exactly one line to stdout. Then flush
   stdout:

   ```
   RESULT,<filename>,match,<lat>,<lon>,<confidence>
   RESULT,<filename>,no_match,,,
   ```

   `lat` and `lon` are the **position of the UAV** (its GPS position, not
   the image center), in WGS84 decimal degrees. `confidence` is optional,
   in [0, 1]. The scoring does not use it.

   A `no_match` line can also hold a position and a confidence, for
   example `RESULT,<filename>,no_match,<lat>,<lon>,<confidence>`. This is
   optional. We keep these values for our records. They are never scored.
5. **Time limit: 30 s for each image.** The time starts when we send the
   row. It stops when your `RESULT` line arrives.

   **Late answer (30–60 s):** the image counts as `no_match`. The
   container continues with the next image.

   **No answer within 60 s, or a crash:** the image counts as `no_match`.
   We restart the container (a new start-up) and continue with the next
   image.

   **Three failures in sequence** (no answer within 60 s, crashes or
   failed start-ups): all the remaining images count as `no_match`.
6. **End.** When stdin closes, exit.

**Rules for stdout and stderr:**
- Only the lines that start with `RESULT,<the current filename>,` count.
  We ignore all other lines on stdout. Thus, a library that prints to
  stdout does no harm.
- A `RESULT` line with a bad status or bad coordinates counts as
  `no_match`.
- Write your logs to stderr. We keep stderr in `serve.stderr.log`.

**Scoring inputs:**
- **Latency** (the first tie-breaker) is the sum of the times for all the
  images, `match` and `no_match`. It does not include the start-up. An
  image without a valid answer within 30 s counts as 30 s.
- We write `results.csv` from your `RESULT` lines, with the columns
  `filename,status,lat,lon,confidence`.

`examples/shell/code/run` is a complete, valid solution in 8 lines of
shell. `starter/code/run` is the Python template.

## 4. Optional preprocessing

We release the evaluation map 24–48 h before the evaluation. You can
preprocess the map on **any hardware that you choose**, with any method.
Training on the map is permitted. After the release, you can also
continue to change your code and weights. There is one condition: the
preprocessing must be **fully automatic**. The `preprocess/` that you
freeze (section 5) must be the output of the frozen `code/preprocess`,
run on the map with the frozen `models/`. Manual steps and manual edits
to `preprocess/` are not permitted.

**Convention:**

Put an executable file named `preprocess` in `code/`. This file takes no
arguments. Write a log to `/data/preprocess/preprocess.log`.

The preprocessing runs in an image that you name. This image can be your
`serve` image, or a different image for any architecture (for example,
x86 with a large GPU). The preprocessing runs with these folders:
- `/data/map` (read-only)
- `/data/code` (read-only)
- `/data/models` (read-only)
- `/data/preprocess` (writable).

`harness/evaluate.py --run-preprocess` runs it in this way. The organizers
can run it again from your frozen files on their own hardware. This
second run makes sure that the preprocessing is automatic and gives the
same result. The preprocessing time (the third tie-breaker) comes from
this second run.

If you do not need preprocessing, do not add `code/preprocess`.

## 5. Freeze and submission

The freeze turns your solution into files that cannot change: a tar of
`code/` + `models/` + `preprocess/`, and a `docker save` of your team
image. You freeze after the map release and before the evaluation (the
freeze deadline will be announced). You commit to these files with one
value. Then you hand them over.

### After the map release

You can continue to change `code/`, `models/` and your team image. If
you have `code/preprocess`, run it on the released map:

```
python3 harness/evaluate.py --image <image> --code myteam/code --models myteam/models \
    --preprocess myteam/preprocess --run-preprocess --map map/ --dataset <dev set>
```

This command writes `myteam/preprocess/`. If you change `code/preprocess`
or `models/`, run it again. The frozen `preprocess/` must be the output
of the frozen `code/preprocess` and `models/` (section 4).

### Before the freeze deadline

1. **Clean `code/`, `models/` and `preprocess/`.** The freeze includes all
   of their contents. Thus, delete caches (`__pycache__/`, `.git/`,
   `.ipynb_checkpoints/`), test outputs and all other files that you do
   not need. `freeze.py` gives a warning about the most common of these
   files.
2. **Freeze:**

   ```
   python3 tools/freeze.py myteam/ --image <image> --team <id> [--preprocess-image <image>] \
       --public-datasets "..." --preprocess-hardware "..."
   ```

   This command checks the folders and the team image (linux/arm64, `FROM`
   the published base image). The published base is identified by its
   layers (`base/published.json`), so a base that you built yourself does
   not pass. Then it writes these files:

   ```
   myteam/frozen/
     solution.tar           code/ + models/ + preprocess/ (symlinks stored as the files they point to)
     image.tar              docker save of your team image
     preprocess_image.tar   only if preprocessing uses a different image
     freeze.json            sha256 of solution.tar, digest of each image, storage,
                            team, declared datasets and preprocessing hardware
   ```

   Then it prints the storage and the **freeze value** (the sha256 of
   `freeze.json`).
3. **Submit the freeze value** before the freeze deadline (method TBD).
4. **Back up `frozen/`** (copy the folder to a second disk or machine).
   Never change it. You cannot make it again: a rebuilt image almost
   always gets a different digest, because Docker records build times.
5. **Test the files that you hand over**, exactly as we will run them:

   ```
   python3 harness/evaluate.py --submission myteam/ --freeze-value <value> --map map/ --dataset <dev set>
   ```

   Add `--run-preprocess` to also run the frozen `code/preprocess` again,
   as we can do (section 4). Then serve uses the new output.
6. **Hand over** `frozen/` (method TBD). Your working `code/`, `models/`
   and `preprocess/` folders are not part of the submission.

To compare `frozen/` with your freeze value at any time, run
`python3 tools/freeze.py myteam/ --check <freeze value>`.

**What we check:** `frozen/` must agree with the freeze value that you
submitted before the freeze deadline. If it does not agree, we reject the
submission. If it agrees, we run exactly the frozen code, models,
`preprocess/` and image.

**Storage** (the second tie-breaker) = the uncompressed size of the layers
that your team image adds to the published base + the files in
`solution.tar` (`code/`, `models/`, `preprocess/`). `map/` does not count.
The uncompressed size is the same on all Docker image stores.

## 6. Answer each image on its own

The answer for an image can depend only on these items:
- That image and its metadata row
- `map/`, `preprocess/`, `models/` and `code/`.

**The test:** if the other test images were different, missing, or in a
different order, does your answer for this image change? If yes, your
solution breaks the rule.

**Not permitted** (examples):
- Tracking or filtering across images (Kalman or particle filter, "stay
  near the last answer")
- Use of test images that you already answered as an additional
  reference (mosaics, indexes, matches between test images)
- Adaptation or normalization with statistics from more than one test
  image
- Use of file names, the order of the images, or timing.

**Permitted:** your solution can keep data from the map or from your own
folders in memory between images. Examples are loaded indexes, cached map
tiles, and a warm GPU.

The organizers can run a random subset of the images again, with one
container for each image, in a different order. Then they compare the
answers.

## 7. Run it yourself

```
python3 harness/make_sample_data.py sample/      # synthetic data, to test the interface
python3 harness/evaluate.py --image <image> --code myteam/code [--models myteam/models] \
    [--preprocess myteam/preprocess --run-preprocess] --map sample/map --dataset sample/dataset
```

- To test the Jetson image on a PC, add `--platform linux/arm64 --cpu`
  (QEMU, no GPU).
- `--shuffle SEED` changes the order of the images.
- `--limit N` runs only N images.

The run folder holds these files:
- `results.csv`
- `timing.csv` (seconds for each image, and the reason for each
  `no_match` that we caused)
- `runtime_profile.csv` (for each image: seconds, peak memory, and the
  mean power, peak power and energy). The memory is the used memory of
  the whole machine. On a Jetson, it includes the GPU memory.
  `summary.json` gives the idle values, so you can subtract them. The
  power is `VDD_IN`, the power into the Jetson module. The power columns
  are empty on a PC.
- `serve.stderr.log`
- `summary.json`
- `score.json` (if the dataset has ground truth).
