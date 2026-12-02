# Why 79 answers were discarded for being late

Analysis of the graded run `runs/submission_20261109_185628`, 500 images,
2026-11-09 18:56–22:11.

> **Superseded.** This analyses the graded run of **2026-11-09**
> (`runs/submission_20261109_185628`, freeze `943fe122…`), where 79 answers
> were lost to the 30 s limit under emulation.
>
> On the submitted freeze `10706deb…` that problem is gone: **0 frames over
> 30 s**, median 13.2 s against 21.9 s, measured on the same machine under
> the same emulation. The document is kept because its diagnosis — that the
> losses were an emulator artefact rather than a fault in the method — is
> what motivated the work that fixed them. For the submitted run's latency
> see `evidence/runtime_profile.csv` and
> [`../docs/graded_run_20261110.md`](../docs/graded_run_20261110.md).

---

**Not a Jetson result.** Every number here was measured on an x86 development
machine running the arm64 submission image under QEMU emulation. See
[Environment](#environment).

---

## 1. Summary

The graded run answered **485 of 500** images with a `match`. The harness
scored only **406**. The difference is 79 correct answers thrown away for
crossing the SPEC's 30 s deadline.

The cause is **not** the method and **not** the algorithm's cost. It is that
the run was executed under CPU emulation of a foreign architecture, which
multiplied every frame's cost by about 22× and placed the median frame at
22.6 s against a 30 s cliff — leaving 33 % headroom, which is less than the
emulator's own run-to-run variance.

The same code, on the same frames, on native hardware: **0 frames late**,
median 1.1 s.

| | arm64 (graded, emulated) | x86 (native) |
|---|---|---|
| Solution answered `match` | 485 | 485 |
| Harness scored `match` | **406** | 485 |
| Discarded as late | **79** | 0 |
| `no_match` by confidence gate | 15 | 15 |
| Accuracy | 0.8066 | 0.9622 |
| Final score (of 60) | 48.40 | 57.73 |
| Points per answer | 9.93 | 9.92 |
| Median error | 2.82 m | 2.79 m |
| p90 error | 5.54 m | 5.54 m |

Points per answer, median error and p90 error are identical to within noise.
**The method is equally accurate in both runs.** Only availability differs.

---

## 2. Environment

### Host (the measuring machine — not the target)

| Item | Value |
|---|---|
| Role | development / evidence machine, **NOT a Jetson** |
| Architecture | x86_64 |
| CPU | AMD Ryzen 7 7800X3D, 8 cores / 16 threads |
| RAM | 30 GiB |
| GPU | NVIDIA GeForce RTX 5060, 8151 MiB, driver 595.99.02 |
| OS / kernel | Ubuntu 24.04.5 LTS, 7.0.0-42-generic |
| Docker | 29.9.2 |

### Emulation

| Item | Value |
|---|---|
| Submission image | `idea4g:dev2`, **linux/arm64**, 8.24 GB |
| Host architecture | linux/amd64 |
| Emulator | `qemu-aarch64` via `tonistiigi/binfmt` |
| Mechanism | every arm64 instruction is translated and executed on the x86 CPU |
| CPUs visible in container | 16 |

### Container flags (from `kit/harness/evaluate.py`, per SPEC §2)

```
--rm --network none --read-only --tmpfs /tmp:size=8g,exec
-e HOME=/tmp --shm-size=2g --platform linux/arm64
```

### Compute device actually used

Both runs logged, at start-up:

```
geoloc.locate: dense device cpu, warm-up FFT 0.67s (not a Jetson number unless this is one)
```

**No GPU in either run.** The correlation FFT ran on the scipy CPU path:

- *arm64:* CUDA is unreachable under QEMU emulation.
- *x86:* the image pins `torch 2.8.0+cu126`, built for sm_50–sm_90. The host
  GPU reports **sm_120**, so no kernel image loads and
  `code/geoloc/dense/correlate.py` falls back to CPU on every call. This
  fallback is by design and the two paths agree to float32.

So the comparison in §1 is CPU-vs-CPU. The GPU is not a variable here.

---

## 3. What the harness recorded

| Metric | arm64 (emulated) | x86 (native) |
|---|---|---|
| Median | 22.6 s | 1.1 s |
| p90 | 32.1 s | 1.3 s |
| Max | 44.1 s | 1.9 s |
| Over 30 s | **81** | 0 |
| Over 60 s | **0** | 0 |
| Total wall clock | 195 min | 8.8 min |

Of the 81 frames over 30 s, **79 carried a `match` answer that was
discarded**; the other 2 were `no_match` anyway and lost nothing.

**Zero frames crossed 60 s.** No crashes, no container restarts, and no
exposure to the SPEC §3 three-failures-forfeits-the-remainder rule. The
failure mode was uniformly "slightly too slow", never "hung".

---

## 4. The issue

### 4.1 Primary cause — a 22× emulation tax against a fixed deadline

Measured per frame, matching the two runs by filename:

```
arm64 / x86 cost ratio:  median 21.9x   mean 22.1x   sd 3.25
                         min    14.4x   max  32.6x
corr(arm64 seconds, x86 seconds) = 0.845
```

QEMU translates each aarch64 instruction into x86 at roughly 22× the native
cost. That alone moves a 1.0 s frame to 22 s. The 30 s deadline then sits only
**33 % above the median**, so a frame needs to be just one third worse than
typical to be discarded.

### 4.2 Why 79 and not 40 — emulator variance, not algorithm cost

The translation factor is not constant. It ranges **14.4× to 32.6×** with a
standard deviation of 3.25 (±15 %). Holding the ratio at its median of 21.9×
and asking which frames *would* have exceeded 30 s:

| | frames |
|---|---|
| Actually late | **81** |
| Predicted late at the median ratio | 40 |
| Late *and* predicted (genuinely expensive) | 28 |
| **Late only because the ratio ran high** | **53** |
| Expensive, but got a favourable ratio and survived | 12 |

**53 of the 81 — about two thirds — were ordinary frames tipped over the line
by the emulator's own variance**, not by anything about the image.

Two contributors to that variance, neither present on real hardware:

1. QEMU's translation-block cache behaves differently depending on which code
   paths a frame exercises.
2. The host was a live desktop running a browser and shell sessions during the
   3.25 h run. Contention is not quantified and should be assumed to have
   added to the spread rather than being the whole of it.

### 4.3 Secondary cause — intrinsic cost varies with altitude

The remaining 28 frames are genuinely more expensive. Measured on native x86,
where emulator noise is absent:

| | late frames | on-time frames |
|---|---|---|
| Native cost, median | 1.25 s | 1.02 s |
| Native cost, max | 1.89 s | 1.49 s |
| Altitude, median | 119.5 m | 149.7 m |
| GSD, median | 0.597 m/px | 0.747 m/px |

The ranges **overlap** — the slowest on-time frame (1.49 s) is dearer than the
median late frame (1.25 s). Lateness is therefore not a property a frame has;
it is where a frame's cost landed relative to a cliff, plus luck.

Late rate by altitude:

| Altitude | n | late | rate |
|---|---|---|---|
| 0–120 m | 147 | 42 | **28.6 %** |
| 120–160 m | 165 | 30 | 18.2 % |
| 160–220 m | 21 | 6 | 28.6 % |
| 220–400 m | 167 | 3 | **1.8 %** |

**The mechanism.** `GSD = max(alt, 100) / cam_fx`, so lower flight gives a
finer GSD (0.499–1.751 m/px across the set). The flattened frame's own
footprint in pixels is roughly invariant to altitude — but the reference
window adds a **fixed 70 m search margin**, and a fixed distance in metres
costs more pixels as the GSD gets finer: 80 px per side at the coarsest GSD,
**280 px at the finest**.

Correlating native cost against that model:

```
corr(cost, (W + 2*70/gsd)^2 ) = 0.572
corr(cost, 1/gsd)             = 0.572
corr(cost, altitude)          = -0.537
```

The direction is confirmed and the effect is real, but r ≈ 0.57 is moderate,
and the reference window area only varies 1.21× across the set while native
cost varies 1.9×. **Window area explains part of the spread, not all of it.**
The rest is per-frame variation not isolated here — plausibly FFT padding to
efficient transform sizes, and whether `crop_consistency` runs — and is not
claimed as established.

---

## 5. Evidence that the method is not at fault

Running the identical solution on two different architectures, independently:

- **The 15 `no_match` refusals are the same 15 files in both runs.** The
  confidence gate made identical decisions.
- **444 of 485 match answers are bit-identical** across architectures; the
  remaining 41 differ only in floating-point noise.
- Points per answer: **9.93** (arm64) vs **9.92** (x86), against a maximum of
  10. When this solution answers, it is almost always inside 1σ.
- Above 300 m: **90 / 90 frames, 10.00 points per answer, on both
  architectures.**

The arm64 run computed the same answers as the native run. What it lacked was
time to deliver them.

This also exercises the SPEC §6 independence property: the same inputs
produced the same outputs under a different execution environment.

---

## 6. What this implies for the Orin NX

**Unverified — no Jetson Orin has run this code.** Extrapolating from the
0.766 s/frame measured natively with a GPU FFT, scaled for the Orin NX 16 GB
at 15 W (4 of 8 Cortex-A78AE cores online at ~1.42 GHz, NEON instead of
AVX-512, ~4 MB L3 instead of 96 MB):

- Estimated **~9 s per frame**, band 6–14 s.
- That is roughly **3× headroom** against the 30 s deadline, versus the 1.33×
  the emulator had.
- At that margin the variance described in §4.2 would not reach the deadline,
  and availability would be expected at the native **0.970**, not 0.812.

The caveat that matters: the figures above are for the **fine stage only**
(a ~70 m search), which is what the frozen submission contains and what was
measured here. A coarse stage that widens the search to the 5 km prior exists
on the experimental branch `feat/exp-samf-eloftr` (`code/geoloc/coarse/`,
`code/geoloc/retrieval/`); it is **not merged into `dev`, not in the frozen
image, and not measured by this run**. Whatever coarse stage ultimately ships
is what will consume the budget, so the 3× headroom above is the allowance it
has to fit inside — not spare capacity.

---

## 7. Conclusion

The 79 discarded answers are an artefact of measuring an arm64 image on an
x86 host through instruction emulation. Two thirds of them were ordinary
frames pushed over a 30 s cliff by emulator variance; the remainder were
low-altitude frames whose fixed 70 m search margin costs more pixels at a
finer GSD.

Nothing in the result indicates a defect in the localisation method. The
honest summary of the run is:

> **Accuracy 0.9622 measured natively; 0.8066 under emulation, the gap being
> entirely availability lost to a 22× instruction-translation tax.**

Both numbers should be reported together, with the latency explanation, and
neither should be presented as a Jetson figure.

---

## 8. Reproducing this analysis

```bash
# the two timing tables compared throughout
evidence/latency_arm64_timing.csv   # arm64, emulated  (graded run)
evidence/latency_x86_timing.csv     # x86, native     (supplementary run)

# columns: filename, status, seconds, note, answer_status,
#          answer_lat, answer_lon, answer_confidence
# a discarded answer has note == "late" and answer_status == "match"
```

Per-frame altitude and the resulting sigma are in the committed
`runs/submission_20261109_185628/score.json` under `per_image`. The full
metadata table (`metadata_used.csv`) is organiser-supplied data and is
deliberately **not committed**, per the data-handling rule in the guidelines
and the `/runs/**` policy in `.gitignore`; GSD is `max(alt, 100) / cam_fx`.
