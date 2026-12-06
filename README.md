# Team 5624: ideaForge end-term submission

Layout follows the End-Term Submission Guidelines (GL p3).

| Path | Purpose |
|---|---|
| `container_jetson/` | Jetson Orin NX image (Dockerfile, `code/` with the `run` entry point, `models/`, README, submission checklist). **Single source of the pipeline code.** |
| `container_gpu/` | x86_64 GPU-server image (Dockerfile FROM the x86 twin, README); its `code/` is a copy of `container_jetson/code` made by `container_gpu/scripts/sync_code.sh` |
| `preprocessing/` | Single-command reference preprocessing, weights, config, README (to do) |
| `report/` | `5624_endterm_report.pdf` |
| `presentation/` | `5624_endterm_presentation.pdf` |

Weights: `container_jetson/models/` (only `high_alt/weights/` is committed; the rest is listed in its README).
