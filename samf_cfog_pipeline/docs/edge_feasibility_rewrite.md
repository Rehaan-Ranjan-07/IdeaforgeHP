# Section 8, Edge Feasibility — rewritten against the submitted graded run

For the report team. Every figure below is from freeze
`10706deb92468056e9df7674c7301d5b8f6cad7de9ae81e2811276d6ab1811b3`,
run `runs/graded_v2b_20261110_143031`, or from `evidence/`. Nothing is
carried over from the 9 November measurements.

**What changed since the current draft, in one line:** the draft says the
pipeline "timed out on 79 frames". It no longer does — **zero frames
exceeded 30 s** in the submitted run.

---

## 8.1 Measured latency and memory

The submission's own measurement is the graded run: the frozen arm64 image
through `evaluate.py --submission`, on an x86 development machine under
QEMU. **An emulated arm64 container reaches no GPU** — the container
toolkit injects an x86-64 `libcuda.so` that an aarch64 process cannot load
— so this is a CPU-only measurement and every frame took the near path.

| Measurement | Latency | Platform |
|---|---|---|
| **Graded run, end to end, 500 frames** | **13.2 s median · 21.7 s p90 · 24.5 s max · 0 over 30 s** | frozen arm64 image, QEMU, CPU only |
| Total latency, 500 frames | 7158 s | as above |
| Peak memory | 9576 MiB (idle 8411 MiB) | as above |
| Near mode, end to end | 0.37 s median | same code in-process, RTX 5060 |
| 5 km mode, end to end | 6.2–8.2 s | same code in-process, RTX 5060 |
| — coarse search over the 10 km circle | 4.5 s from the stored feature map; 6.2 s when computed live | RTX 5060 |
| — detailed checks | 4 candidates checked of 16, re-check confirmed | RTX 5060 |
| Pre-flight cost estimate | 0.395 s per frame | measured in the graded run |
| Map preparation, 917 km² at 0.28 m | 513 s, once per map | RTX 5060, CPU path |

Power and energy are absent by necessity: there is no INA3221 rail off the
device, so `evidence/runtime_profile.csv` leaves those columns empty rather
than substituting a host reading.

## 8.2 Orin NX status and execution safeguards

**The pipeline is untested on an Orin NX.** No latency, memory or power
figure in this report is a device measurement, and the one above is an
emulated-CPU figure that does not predict the device in either direction —
the Orin runs its FFT on a GPU, this run had none.

On a real Orin the GPU path additionally requires NVIDIA's JetPack PyTorch
build in the image and the NVIDIA container runtime; whether the GPU is
reachable from inside the official container is an open question to the
organisers.

Three safeguards hold the 30 s limit, and the graded run exercised all of
them:

- **A cost pre-flight.** Before the 10 km rough search runs, the solution
  times one representative unit on the live machine and extrapolates. In
  the graded run it projected **817–1047 s** against the **10.4 s** of
  budget remaining, refused, and answered from the near path — on every
  frame, at a cost of 0.395 s each.
- **A hard per-image deadline** (22 s). Once spent, the search stops trying
  further headings, skips the tilt refinement, and treats a check that
  could not run as unverifiable — which is a `no_match`, never a guess.
- **A cheaper coarse option** (5 headings instead of 9) remains available
  if an Orin measurement shows the rough search close to the limit.

Near mode needs no GPU: 13.2 s median on an emulated arm64 CPU, 0.37 s
natively.

**What this means for the 5 km capability.** It is implemented, wired and
exercised — but the graded run did not measure it, because the pre-flight
correctly refused it on hardware with no GPU. Its only real-data evidence
is a smoke test at a true 5 km offset: the rough search returned 16
candidates, the true place at rank 0, the ±250 m re-check confirmed rather
than moved it, median error 2.7 m. That is three frames, not a score, and
should be quoted as such.

## 8.3 Storage, preprocessing and optimisations applied

Total frozen storage **5.87 GB**, from `frozen/freeze.json`:

| Component | Size |
|---|---|
| `preprocess/` — feature map 2.10 GB, pyramid 2.38 GB | **4.48 GB** |
| image above the published base | 1.28 GB |
| `models/` — Copernicus GLO-30 DEM, four tiles | 0.11 GB |
| `code/` | 0.3 MB |

**No model weights ship.** The dense CFOG method needs none, so `models/`
is the DEM alone.

The preparation is deterministic: an independent rebuild of the whole
917 km² map produced **byte-identical output across all 11 files**, which
is what the organisers re-run as the third tie-breaker.

Optimisations, each verified not to change an answer:

- **Shared map spectra.** The map window's features and FFTs are computed
  once per frame and reused by every heading, the crop test and the block
  search. A `setdefault` call was silently recomputing them on every
  invocation; fixing it alone took near mode from 0.54 s to 0.34 s.
- **GPU-resident correlation.** Templates, spectra, score maps and peak
  extraction stay on the GPU; only a small score map returns.
- **Radix-friendly FFT padding.** Transforms are padded to lengths whose
  only factors are 2, 3, 5 and 7. A 5287 px transform cost 25 ms against
  3.6 ms at 5292.
- **Two-resolution near search.** Headings are tried at 1.0 m and only the
  winner is refined at full resolution, with a full-resolution fallback
  whenever the coarse crop spread exceeds 3 m.
- **Precomputed feature map.** Computing the map's CFOG live costs ~10 s of
  a 12.8 s search; read from `preprocess/` the rough search is ~4.5 s.
- **Tilt refinement above 300 m only.** Below that a 0.5° tilt error is
  under 3 m against a tolerance of at least 8 m.

**Net effect against the previous freeze**, same machine, same emulation:
median 21.9 s → **13.2 s**, and frames lost to the 30 s limit 66 → **0**.
