# How the evaluation works

This page is a one-page overview. The exact rules are in
`interface/SPEC.md`.

## The task

A UAV flies over a region. For each UAV image, your solution finds the
position of the UAV. It matches the image with a satellite map to find
this position. It answers with a latitude and a longitude, or with
`no_match`.

## What you hand in

| Part | What it is | Required |
|---|---|---|
| Team image | Your environment: libraries and system packages, built `FROM` the base image. | yes |
| `code/` | Your solution. It must contain an executable file named `run`. You can use any language. | yes |
| `models/` | Weights and other large files. | no |
| `preprocess/` | The data that your solution makes from the map before the evaluation (for example, indexes and descriptors). | no |

We supply two more folders:

| Folder | What it is |
|---|---|
| `map/` | The satellite map: GeoTIFF files. |
| `dataset/` | The UAV images (16-bit PNG) and `metadata.csv`, with one row for each image. |

## How one run works

All of these steps occur on a Jetson Orin NX 16 GB. They occur in a Docker
container with no network and a read-only file system. Only `/tmp` is
writable.

1. We start `/data/code/run serve`.
2. Your solution loads the data that it needs and prints `READY`. This
   start-up is not timed, but it has a limit of 10 minutes.
3. We send the CSV header of `metadata.csv` on stdin.
4. For each image:
   1. We put only this image in `/data/dataset/images/`.
   2. We send its metadata row on stdin.
   3. Your solution prints one line on stdout:
      `RESULT,<filename>,match,<lat>,<lon>,<confidence>` or
      `RESULT,<filename>,no_match,<lat>,<lon>,<confidence>`. In a
      `no_match` line, the position is optional and is not scored. If you
      have a best guess, please send it.
   4. Your solution has 30 seconds. A later answer counts as `no_match`.
      If there is no answer within 60 seconds, or if it crashes, the image
      counts as `no_match` and we restart the container.
5. When stdin closes, your solution exits.

Your solution must answer each image on its own. It must not track the
UAV across images. It must not use file names, the order of the images,
or timing.

```
 harness                                your container
 -------                                --------------
 docker run ... /data/code/run serve ─►  load models, map, preprocess/
                                    ◄─  READY
 header line                        ─►
 row for image 1                    ─►  localise image 1
                                    ◄─  RESULT,img1.png,match,26.91,70.91,0.8
 row for image 2                    ─►  ...
```

## Scoring

The error is the distance between your answer and the true position of
the UAV. We score the error against σ = √(8² + (3 × GSD)²) meters. GSD is
the ground size of one image pixel at the altitude of the UAV.

| Error | Points |
|---|---|
| ≤ 1σ | +10 |
| ≤ 2σ | +6 |
| ≤ 4σ | +3 |
| ≤ 8σ | 0 |
| > 8σ | −20 |
| `no_match` | 0 |

A wrong answer costs more than no answer. To break a tie, we use three
values in this sequence: total latency, storage, preprocessing time.

## Timeline of the final evaluation

1. **Map release**, 24–48 hours before the evaluation.
2. **Development and preprocessing.** You can continue to change your
   code, models and team image. If you have the optional
   `code/preprocess`, run it on the map. You can run it on any hardware.
   It must be automatic: no manual steps.
3. **Freeze**, before the evaluation (the deadline will be announced).
   Run `python3 tools/freeze.py myteam/ --image <image> --team <id>`.
   This command packs `code/`, `models/`, `preprocess/` and your team
   image into `myteam/frozen/`. Then it prints one freeze value. Submit
   this value before the deadline. Back up `frozen/`. From this point,
   `frozen/` is your submission and it must not change. Hand over
   `frozen/`.
4. **Evaluation.** We compare `frozen/` with your freeze value. Then we
   run it on a blind dataset. You never see this dataset. We can also run
   your frozen `code/preprocess` again, to check it and to time it.

## Test it yourself

`harness/evaluate.py` runs your solution exactly as the evaluation does.
Then it validates and scores the results. For the commands, see step 5 of
`README.md`. For all the options, see `interface/SPEC.md` section 7.
