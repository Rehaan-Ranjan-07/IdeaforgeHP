# What the submission must contain, and where we stand

Team `5624`. One row per requirement, each marked **met**, **not met** or
**unknown**, with the file that satisfies it or the reason it does not.

The authorities, in order:

1. `kit/interface/SPEC.md` — the technical contract. It outranks everything,
   including the guidelines PDF and this file: *"If this document and
   SPEC.md disagree, SPEC.md is correct"* (guidelines, section 1).
2. `docs/ideaForge_mid_revised.pdf` — the Mid-Term submission guidelines:
   deliverables, naming, page limits, declarations, disclosure.
3. `kit/tools/freeze.py` and `kit/harness/evaluate.py` — what is actually
   checked, mechanically.

Audited on 2026-11-10 against `dev` at `35d4202`. **Nothing in this repo has
ever run on a Jetson Orin NX**, so every row about latency, memory, power or
energy on the device is *unknown* by construction, and says so.

The marks below describe the mid-term freeze and the records around it. The
pipeline is being rewritten; a row marked met today is met for the artefact
that exists today, and the re-run will have to re-establish several of them.

---

## 1. The ZIP: name and structure (guidelines section 2)

| # | Requirement | Mark | Where |
|---|---|---|---|
| 1.1 | ZIP named exactly `5624_midterm_submission.zip` | **met** | `scripts/midterm_package.sh` writes `${TEAM}_midterm_submission.zip` at the repo root |
| 1.2 | Top level is `report/`, `evidence/`, `container/`, `frozen/`, `DECLARATIONS.md` and nothing else is required | **met** | `scripts/midterm_package.sh`, step 3 |
| 1.3 | `report/5624_midterm_design_note.pdf` | **met** | `report/5624_midterm_design_note.pdf`, built from `report/5624_midterm_design_note.typ` by `report/build.sh` |
| 1.4 | `evidence/results.csv` — `filename,status,lat,lon,confidence` | **not met** | no graded run of the *current* freeze exists; see 4.3 |
| 1.5 | `evidence/score.json` | **not met** | same run as 1.4 |
| 1.6 | `evidence/runtime_profile.csv` — latency, peak memory, mean and peak power, energy, per image | **not met** | same run as 1.4; and off a Jetson the power and energy columns come out empty (see 5.2) |
| 1.7 | `evidence/summary.json`, with idle memory and power | **not met** | same run as 1.4 |
| 1.8 | `evidence/ablation_study.csv` | **met, stale** | `evidence/ablation_study.csv`, 8 rows; every number is from the superseded pipeline (see section 7) |
| 1.9 | `evidence/failure_analysis.pdf` **or** `.md` | **met, stale** | `evidence/failure_analysis.md` |
| 1.10 | `evidence/reproduce.sh` or `.py`: runs `evaluate.py --submission` on `frozen/`, sets all seeds, gives the versions we add to the base | **met** | `evidence/reproduce.sh` — seeds at lines 74–98, versions read from inside the frozen image |
| 1.11 | `container/Dockerfile`, `FROM uav-geoloc-base:jp6-arm64`, with the files it copies in | **met** | `container/Dockerfile` + `container/requirements.txt` + `container/gpu_check.py`, copied into `container/` by the packaging script |
| 1.12 | `frozen/solution.tar`, `frozen/image.tar`, `frozen/freeze.json`, plus `preprocess_image.tar` if preprocessing uses another image | **met for the 2026-11-09T20:16Z freeze** | `frozen/` exists in the working checkout (gitignored, never committed); `freeze.py --check 700d67fa…` prints `FREEZE OK` |
| 1.13 | `DECLARATIONS.md` | **met** | `DECLARATIONS.md` |

Nothing else may be added at the top level, and `evidence/supplementary_x86/`
is ours, not theirs — it is extra, clearly labelled, and does not displace
any required file.

---

## 2. The design note (guidelines sections 1.1 and 5)

| # | Requirement | Mark | Where |
|---|---|---|---|
| 2.1 | At most **10 pages of main content**; title page, contents and pure code appendices do not count | **met** | 11 PDF pages = 1 title + 1 contents + **9 numbered** |
| 2.2 | Covers **Approach**: cross-modal LWIR→optical matching, use of metadata, search within the 5 km prior | **met** | `.typ` section 2 (`= Approach`, line 119) |
| 2.3 | Covers **Data & Models**: public datasets, pretrained models, synthetic data, with licences | **met** | `.typ` section 3 (line 358), and `DECLARATIONS.md` |
| 2.4 | Covers **Reject Strategy**: how confidence is estimated, and why `no_match` given −20 vs +10 | **met** | `.typ` section 4 (line 414) |
> **The Jetson gap is an accepted risk, decided 10 Nov 2026.** Rows 2.5,
> 3.11, 4.4 and the device half of 3.3, 3.6 and 5.2 cannot be met: we have
> no Orin NX and will not have one before the deadline. They stay marked
> *not met* because they are, but they are not open work — nobody should
> spend the remaining time on them. What we do instead is declare the gap
> rather than paper over it: `evidence/system_specs.md (generated at package time by scripts/system_specs.sh)` opens with "This is
> not a Jetson Orin NX" and names the measuring machine, the design note's
> Edge Feasibility section says so directly, and `summary.json` records
> `power: None` instead of substituting a host reading. The guidelines
> permit a run on the team's own hardware provided the machine is stated.
> Tracked as issue #18, closed as accepted.

| 2.5 | Covers **Edge Feasibility**: latency, memory, storage and power **on the Orin NX 16 GB at 15 W**, measured with the kit harness into `evidence/runtime_profile.csv` | **not met** | `.typ` section 5 declares honestly that we have no Orin. The guidelines ask for an Orin measurement; we cannot produce one. This is the single largest unmet requirement. |
| 2.6 | Covers **Limitations**: water, cloud, haze, featureless terrain, night, seasonal change, high altitude | **met** | `.typ` section 6 (line 702) |
| 2.7 | Covers **Evolution**: mid-term → final plan | **met** | `.typ` section 7 (line 798) |
| 2.8 | Carries the team code and **no** institute or personal name | **met** | `#let TEAM = "5624"`; PDF `Author: 5624`; `pdftotext` of the built PDF contains no institute, personal name, email or local path |
| 2.8b | `evidence/system_specs.md (generated at package time by scripts/system_specs.sh)` describes the machine that actually measured the evidence | **met** | `scripts/system_specs.sh:69` — the limitation note is gated on `uname -m != aarch64` and states the real one (QEMU gives an arm64 container an x86-64 `libcuda.so` that an aarch64 process cannot load, so the harness runs `--cpu`). It previously printed an sm_120 note about the deleted x86 image, unconditionally, inside the submission. Issue #20, fixed. |
| 2.9 | The numbers in it match the evidence files | **unknown** | they match `evidence/` today, but both describe the superseded pipeline; see section 7 |
| 2.10 | Fixed and reported random seeds; versions of software added to the base (guidelines section 5) | **met** | `.typ` section 8 (line 855); `evidence/reproduce.sh` prints both |

---

## 3. The working solution (guidelines section 1.3, SPEC sections 1–3, 6)

| # | Requirement | Mark | Where |
|---|---|---|---|
| 3.1 | Team image is `linux/arm64` and built `FROM` the published base, identified by base-layer **chain ID** | **met** | `container/Dockerfile`; `freeze.py --check-base`; `tests/test_build_contract.py::test_pins_match_versions_env` |
| 3.2 | Starts with `/data/code/run serve` and **no other arguments** | **met** | `code/run`; `tests/test_serve_protocol.py` |
| 3.3 | Prints one `READY` line after start-up, start-up within 10 min | **met** (protocol) / **unknown** (10 min on an Orin) | `code/run`; the budget has never been timed on the device |
| 3.4 | Exactly one `RESULT,<filename>,…` line per row, flushed; nothing else on stdout; logs to stderr | **met** | `code/run`; `tests/test_serve_protocol.py` |
| 3.5 | Reads the CSV with a CSV parser, not a split on commas; `filename` is the first column | **met** | `code/geoloc/io.py` |
| 3.6 | Answers each image within **30 s** | **unknown** | never measured on an Orin. Under QEMU on a PC, frames land at 15–31 s against the 30 s cliff — an emulator property, not a device figure |
| 3.7 | No network at run time; nothing downloaded | **met** | `--network none` in the harness; no run-time fetch anywhere in `code/`; `HF_HUB_OFFLINE=1` in the image |
| 3.8 | Writes nothing outside `/tmp` during serve | **met** | `code/geoloc/config.py` documents the mount table; no write path outside `/tmp` |
| 3.9 | Per-image independence: no tracking, no cross-image state, nothing from file names, order or timing (SPEC section 6) | **met** | `tests/test_independence.py` |
| 3.10 | No `.engine` / `.plan` committed or baked into the image; engines built in `/tmp` at start-up | **met** | `.gitignore`; `tests/test_build_contract.py::test_no_gpu_work_in_the_build` |
| 3.11 | **Run and test on a Jetson Orin NX 16 GB in 15 W mode** | **not met** | we have no Orin. Not fixable in this repo. |

---

## 4. The freeze (guidelines section 2 steps 1–3, SPEC section 5)

| # | Requirement | Mark | Where |
|---|---|---|---|
| 4.1 | Freeze with `tools/freeze.py --team <team_code>` | **met for the latest freeze** | `frozen/freeze.json` says `"team": "5624"`, value `700d67fa…`, logged in `docs/submissions.md` |
| 4.2 | The frozen files pass `freeze.py --check` | **met** | `python3 kit/tools/freeze.py . --check 700d67fa…` → `FREEZE OK` |
| 4.3 | The evidence must come from `evaluate.py --submission` **of that freeze** | **not met** | both committed graded runs (`runs/submission_20261109_185628`, `runs/submission_20261110_011210`) carry `"team": "TEAMCODE"` in their `summary.json` — they are runs of the *earlier* freeze `943fe122…`, not of `700d67fa…`. Whatever we submit, the four harness outputs must come from a run of the freeze we actually hand over. |
| 4.4 | That run on a **Jetson Orin NX 16 GB in 15 W mode** | **not met** | no device |
| 4.5 | `preprocess/` must be exactly what the frozen `code/preprocess` produces (SPEC section 4) | **not met** | `frozen/freeze.json` records `"preprocess": 0` bytes, yet `code/preprocess` exists and `code/geoloc/mapprep/loader.py` is written to read a prepared map from `/data/preprocess`. `freeze.py` warns about this case. The next freeze must run `evaluate.py --run-preprocess` first. |
| 4.6 | `--public-datasets` must name the datasets we used | **not met** | `frozen/freeze.json` says only `"Copernicus DEM GLO-30"`. `DECLARATIONS.md` now also declares Sentinel-2 L2A. The next freeze must pass both. |
| 4.7 | Preprocessing is **fully automatic**, deterministic, no manual edits | **unknown** | `code/preprocess` takes no arguments and sorts its output, but no end-to-end re-run has been compared byte-for-byte |
| 4.8 | `code/`, `models/`, `preprocess/` cleaned of `__pycache__/`, `.git/`, `.ipynb_checkpoints/` and test outputs before freezing | **met** | `scripts/freeze.sh` strips them, and `freeze.py` warns |
| 4.9 | `frozen/` backed up to a second disk the moment it exists | **unknown** | not verifiable from the repo. Ask before refreezing — it cannot be remade. |
| 4.10 | Freeze value submitted before the deadline | **unknown** | not visible here |
| 4.11 | A freeze is made only from a clean tree, and the commit is tagged `freeze-<YYYYmmdd-HHMM>` with the freeze value in the tag message | **met for the latest freeze** | `scripts/freeze.sh` refuses a dirty tree; tag `freeze-20261110-0147` on `6190f1c` (an ancestor of `dev`) carries `freeze 700d67fa… (team 5624)`. The two earlier rows of `docs/submissions.md` have no tag, which is fine — they were superseded within hours and never submitted. |

---

## 5. Disclosure, and the data-handling rule (guidelines section 3)

| # | Requirement | Mark | Where |
|---|---|---|---|
| 5.1 | **CRITICAL RULE** — nothing in the submission reveals the institute: report, file names, code comments, logs, Docker image names, labels, image metadata | **met** | `grep -rniE 'iitg\|iit[ _-]?guwahati\|guwahati\|techboard'` over the repo matches only the audit pattern in `scripts/midterm_package.sh`; `pdftotext` of the design note is clean; `docker history --no-trunc idea4g:dev2` and `docker inspect idea4g:dev2` are clean, and the only labels present are the organisers' own, inherited from the base |
| 5.2 | Check the image with `docker history` and `docker inspect` before submitting | **met, and now automatic** | `scripts/midterm_package.sh` runs both and says so when the image is not loaded. It no longer greps `image.tar`'s compressed blobs: that reported a hit every run, and the hit was noise — `iitg` matched 7 times in 2.8 GB where random strings matched 6–11, and every match read `IiTG`/`iItg`/`iiTg` |
| 5.3 | No placeholder `TEAMCODE` anywhere in the submission | **met for the submission, not met for the records** | `frozen/freeze.json` is `5624`. But `runs/submission_20261109_185628/summary.json`, `runs/submission_20261110_011210/summary.json` and the first row of `docs/submissions.md` all record `TEAMCODE`. Those are faithful records of a freeze that really was labelled that way, so they are left alone; `scripts/freeze.sh` and `scripts/midterm_package.sh` now refuse the placeholder so it cannot recur. |
| 5.4 | The UAV images and the map files are **not** in the submission | **met** | `.gitignore` blocks `/map/`, `*.tif`, `/data/`, `/dataset/`, `*.png` (except `docs/**`), `/runs/**` apart from the two JSON summaries, and `evidence/run_*/`; `metadata_used.csv` is deliberately never committed, and `docs/latency_analysis.md` section 8 says why |
| 5.5 | The output of `code/preprocess` and our model weights **may** be included | **met** | the DEM tiles ship in `models/`; `preprocess/` is regenerated, never committed |
| 5.6 | No agent or tool attribution in commits, tags or PRs | **met** | `git log` carries no `Co-Authored-By:` and no generation line |

---

## 6. What the judges actually run (guidelines section 4, 20 % of the mid-term)

| Rubric | Weight | Mark | Note |
|---|---|---|---|
| Idea & Approach | 40 % | **met, being replaced** | the note argues the current method; the rewrite changes it |
| Documentation & Evidence | 40 % | **partly met** | the design note, ablation and failure analysis exist and are complete in form. "Results that `reproduce.sh` regenerates" holds only if `evidence/` and `frozen/` come from the same freeze (4.3). "Runtime profile measured on the Orin" is **not met** (2.5). Declarations are now complete (1.13). |
| Container & Interface Compliance | 20 % | **met except on the device** | `freeze.py --check` passes, the image is `FROM` the base, the protocol tests pass. `evaluate.py --submission` **on an Orin** has never been run. |

---

## 7. Every number that a new graded run invalidates

The task is not to guess replacements. It is to know, in one pass, what has
to be rewritten the moment the new pipeline is re-run. **Do not edit any of
these by hand** — the four harness outputs in particular must be copied
unchanged from the run (`docs/submission_checklist.md` (this file), "The order the guidelines
require").

### Files that are entirely measurement

| File | What it holds |
|---|---|
| `evidence/ablation_study.csv` | all 8 rows: accuracy, availability, errors, `latency_median_s`, and the hardware string in every row |
| `docs/latency_arm64_timing.csv` | 500 per-frame rows, emulated arm64 |
| `docs/latency_x86_timing.csv` | 500 per-frame rows, native x86 |
| `runs/submission_20261109_185628/{score,summary}.json` | graded run of freeze `943fe122…` (team `TEAMCODE`), 500 images |
| `runs/submission_20261110_011210/{score,summary}.json` | 50-image smoke run: accuracy 0.82, 6 late, `"team": "TEAMCODE"` |
| `runs/supplementary_20261109_221158/{score,summary}.json` | native x86 run, 500 images |
| `runs/supplementary_20261110_013130/{score,summary}.json` | native x86 smoke run |

### Prose that quotes those numbers

| File | Lines | The numbers |
|---|---|---|
| `docs/latency_analysis.md` | 1, 3, 14–15, 21, 29–36, 99–106, 122–123, 132–146, 165–169, 212, 234–238, 253, 262, 283 | the whole document is about one run: "79 answers discarded", 485 answered / 406 scored, accuracy 0.8066 vs 0.9622, final 48.40 vs 57.73, median 22.6 s vs 1.1 s, p90 32.1 s, max 44.1 s, 81 over 30 s, the 22× emulation factor and its 14.4–32.6× spread, the 53/28 split, the late-rate-by-altitude table, 444/485 bit-identical, the ~9 s/frame Orin extrapolation and the 0.970 / 0.812 availabilities, and the run folder name `runs/submission_20261109_185628` |
| `evidence/failure_analysis.md` | 51–57, 68, 88–118, 134–138, 162–165, 285, 322, 331 | accuracy 0.9588, 483 answered / 17 refused, 474 within 1σ, the 17-row refusal table, the gate-off rescore 0.9814, the 200-frame wrong-geometry table (0.7905 / 0.6330, 18 fixes beyond 8σ, 298.24 m), the median scores 0.257 vs 0.079, `cam_fx` 200.27, the 8.2 % low-gradient figure, 0.7417 vs 0.9433 |
| `docs/submission_checklist.md` (this file) | 91, 118–120 | "accuracy 0.959, 483 answered, 474 within 1 sigma, 0 wrong answers, median error 2.7 m"; the 15–31 s per-frame emulation cost; the 0.70 s median in the FFT-path table |
| `report/5624_midterm_design_note.typ` (and its PDF) | 48, 174, 254, 263, 274, 300–331, 350, 433–464, 482, 515, 567–663, 692, 717–777, 846–847, 898 | accuracy 0.959 / 96.6 % / 2.7 m in the summary; 4794 of 5000 points; p90 0.86 s; 0.825 and 0.699; the ablation table at 451–464 and the 57.53 / 58.88 of 60; 0.791 at 200 frames; 18 fixes beyond 8σ and 298.2 m; "the whole 0.32 of accuracy"; 0.079 vs 0.257; 0.892 for the MatchAnything pipeline; 29.2 %; the 70 m regime caveat |
| `README.md` | 13 | "scores **0.959** on the 500-frame development set" |
| `docs/run_elsewhere.md` | 92–93 | "23-26 s" per image under emulation, "the native accuracy is 0.959" |
| `docs/port_plan.md` | 14, 200, 206 | 0.959, and the near/5 km comparison table — *other work is in flight here; leave it to that branch* |
| `docs/decisions.md` | 229, 279 | 0.959 and "4794 / 5000 points" — *other work is in flight here; leave it to that branch* |
> **Storage budget.** The submission may be up to **512 GB** (confirmed by
> the team, 2026-11-10). Storage is the competition's *second* tie-breaker,
> behind total latency, so size is a tie-break input and not a limit worth
> trading latency or accuracy for. For scale: the 2026-11-09 freeze was
> 1.39 GB, and a fully prepared map adds roughly 9.8 GB — about 2 % of the
> budget.

| `docs/submissions.md` | 19–21 | the storage figures of the three freezes. A new freeze appends a row; the old rows stay. |
| `SHA256SUMS.frozen.txt` | all 3 | tied to freeze `700d67fa…`; a new freeze replaces the file |
| `DECLARATIONS.md` | section 1.1 | "4 GeoTIFF tiles … 109,015,012 bytes" — a measurement, and it changes if the DEM tile set changes |

### Where the two existing graded runs disagree

The repo and the team hold two different graded numbers for the **same
freeze**, both emulated arm64 on non-Jetson hardware: accuracy 0.807 with 79
late answers (`docs/latency_analysis.md`), and accuracy 0.9262 with 18
late on another machine. Neither is wrong and neither will be the final
number — the spread *is* the finding, and it is about the host, not the
method. When the new numbers land, say which machine produced each, and do
not quote one without the other.

---

## 8. The order to do things in, next time

The guidelines fix this sequence and it is easy to get wrong, because the
freeze comes **before** the run that is graded.

1. Run `code/preprocess` on the released map:
   `evaluate.py --run-preprocess` — otherwise `preprocess/` freezes empty
   (4.5).
2. Commit everything. `scripts/freeze.sh` refuses a dirty tree.
3. `scripts/freeze.sh --team 5624 --image <arm64 tag>
   --public-datasets "<everything in DECLARATIONS.md section 1>"` (4.6).
4. **Back `frozen/` up to a second disk.** It cannot be remade.
5. Tag the commit `freeze-<YYYYmmdd-HHMM>` with the freeze value in the tag
   message (4.11).
6. Run the **frozen** solution: `evaluate.py --submission . --freeze-value
   <value>`, on the best hardware available, and copy `results.csv`,
   `score.json`, `runtime_profile.csv` and `summary.json` into `evidence/`
   **unchanged** (4.3).
7. Refresh every file in section 7 from that run, in one pass.
8. `scripts/midterm_package.sh --team 5624 …`, and read its audit output
   rather than the exit code alone.
9. Submit the freeze value before the deadline.
