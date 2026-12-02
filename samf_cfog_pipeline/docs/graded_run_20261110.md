# Graded run of the mid-term submission — 10 November 2026

Team **5624**. Freeze
**`10706deb92468056e9df7674c7301d5b8f6cad7de9ae81e2811276d6ab1811b3`**,
tagged `freeze-20261110-1000`.

This is the record of what we ran, what it scored, and — the part that
matters more — what the score does and does not mean.

---

## 1. What was run

`kit/harness/evaluate.py --submission .` against the frozen artefact, so
the harness unpacked `frozen/solution.tar` and ran **that** code, not the
working tree. The freeze was verified before the run and again after:

```
FREEZE OK: 10706deb92468056e9df7674c7301d5b8f6cad7de9ae81e2811276d6ab1811b3
```

| | |
|---|---|
| Run folder | `runs/graded_v2b_20261110_143031` |
| Dataset | the organisers' 500-frame development set |
| Platform | `--platform linux/arm64 --cpu` — the frozen arm64 image under QEMU |
| Machine | x86 development PC. **Not a Jetson Orin NX.** |

A first, identical run (`runs/graded_v2_20261110_100142`) was made earlier
the same day. Section 4 compares them.

## 2. Result

```
VALID
altitude         n   avail  points  pts/ans  median_m    p90_m
0-300 m        410   98.5%    4036     9.99       2.5      4.8
300-1000 m      90  100.0%     900    10.00       2.6      5.1
ALL            500   98.8%    4936     9.99       2.5      4.8
accuracy 0.9872 (95% CI 0.9772..0.9960) | final score 59.23 / 60
```

| | |
|---|---|
| Accuracy | **0.9872** (95 % CI 0.9772–0.9960) |
| Final score | **59.23 / 60** |
| Availability | 98.8 % — 494 answered, 6 `no_match` |
| Points per answer | 9.99 |
| Error | median **2.50 m**, p90 4.84 m |
| Points | **493 frames at +10**, 1 at +6, 6 at 0 |
| **Answers beyond 8σ** | **0** |

Validity: `late 0 · timeouts 0 · crashes 0 · restarts 0 · malformed 0`.

### Latency (not truncated at 30 s)

| | |
|---|---|
| min / median / max | 7.6 / **13.2** / 24.5 s |
| p90 / p95 | 21.7 / 22.8 s |
| total | 7158 s |
| **frames over 30 s** | **0** |

Memory peak 9576 MiB (idle 8411). No power or energy figures: there is no
INA3221 rail off the device, so `runtime_profile.csv` leaves those columns
empty rather than substituting a host reading.

Storage 5.87 GB — `image_above_base` 1.28 GB, `code` 0.3 MB, `models`
109 MB, **`preprocess` 4.48 GB**.

## 3. How to read 0.9872 — the caveat that matters

`kit/interface/metadata.schema.json`, on `lat_sc`:

> search center. The true position is within 5 km of it. **In the
> development set, it is equal to the ground truth.**

It is not approximately equal. All 500 rows of the development metadata
have `lat_sc` **byte-identical** to `lat_gtruth`. So a ~70 m search centred
on `lat_sc` is searching around the answer, and finds it by construction. A
solution that simply echoed `lat_sc` would score 1.000 on this set.

**The accuracy is therefore flattered and is not an estimate of blind-set
performance.** What is *not* flattered, and what this run genuinely
establishes:

- the submission is `VALID` and the protocol holds over 500 consecutive images;
- **zero** late answers, hard timeouts, crashes, restarts or malformed lines;
- the latency distribution — median 13.2 s, max 24.5 s, nothing over 30 s;
- peak memory and storage;
- **zero answers beyond 8σ** — the gate refused 6 frames rather than guess,
  and a wrong answer costs −20 against 0 for `no_match`.

## 4. Reproducibility (SPEC section 6)

The organisers re-run a random subset, one container per image, in a
different order, and compare. Two independent full runs of this freeze, six
hours apart:

| | |
|---|---|
| Frames | 500 |
| Same status | **500 / 500** |
| Both `match` | 494 |
| **Bit-identical lat/lon** | **494 / 494** |
| Differing answers | **0** |

Not one answer moved, to the last digit written.

## 5. Latency against the previous freeze

The freeze this supersedes (`700d67fa`, the near path only) was run on the
same machine under the same emulation:

| | `700d67fa` | **this freeze** |
|---|---|---|
| latency median | 21.9 s | **13.2 s** |
| frames over 30 s | 66 | **0** |
| answers lost to the clock | 66 | **0** |

The gain comes from work that does not change an answer: map-side FFTs
computed once per image instead of once per template, transforms padded to
radix-friendly lengths, a GPU-resident search, and a `setdefault` call that
was silently recomputing the map features on every invocation.

## 6. The 5 km search — measured, but not by this run

The submission carries both a near path and a 5 km path. **This run
exercised only the near path**, and that is correct behaviour rather than a
failure: an emulated arm64 container reaches no GPU at all — the container
toolkit injects an x86-64 `libcuda.so` that an aarch64 process cannot load —
so the rough search over the 10 km circle projects ~900 s per frame on an
emulated CPU. The solution's own pre-flight sees that against the ~10 s of
budget left, refuses, and answers from the near path:

```
coarse: skipped, 5112x5142 cells x 36 templates projects 895.8s on cpu
        against 10.4s left (probe 387ms)
geoloc.locate: rough search projection, falling back to the near path
```

That happened on every frame, costing ~0.39 s each to decide.

Run in-process with CUDA available, over datasets whose search centre was
displaced a known distance from the truth, the 5 km path does engage and
does work — 16 candidates from the prepared feature map, the true place at
rank 0, the ±250 m re-check confirming rather than moving it. **That
measurement is a 3-frame smoke test only** (3/3 answered, 0 wrong, median
error 2.7 m, ~7.4 s per frame at a 5 km offset). The 100-frame measurement
was started and stopped before it reached the displaced sets.

So: the 5 km capability is implemented, wired, unit-tested and smoke-tested
on real data at a real 5 km offset — and it has **no statistically
meaningful accuracy number** behind it. Nobody should quote one.

## 7. What is not verified

- **No Jetson Orin NX has run any of this.** No latency, memory, power or
  energy figure here transfers to the device. This is an accepted gap, not
  an oversight.
- Whether the GPU is reachable from inside the official container on an
  Orin is an open question to the organisers. If it is not, the 5 km path
  will refuse there exactly as it does here.
- The 5 km path's *engage* side has never been observed inside an arm64
  container, because no container available here reaches a GPU.
- Every threshold in the method was measured by the upstream pipeline on a
  laptop RTX 4060, not re-measured in this repository.

## 8. Reproducing this

```bash
evidence/reproduce.sh --dataset <dev set> --map <map dir>
```

It defaults `--freeze-value` to the freeze above, so a bare run verifies
`frozen/` before it scores anything. `evidence/` holds the four harness
outputs copied unchanged, hash-matched against the run folder.
