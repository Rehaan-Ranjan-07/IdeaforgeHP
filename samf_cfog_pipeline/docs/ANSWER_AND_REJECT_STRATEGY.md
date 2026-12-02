# Answer and reject strategy after the top 50 (current pipeline = variant `blocks_wide`, 2026-11-30)

What this covers: everything from "the retrieval has given us a list of places" to "we output a lat/lon or *no match*". Where each number comes from is marked:

* **derived** – follows from the scoring rule, the task spec, or geometry; nobody chose it.
* **choice** – a free design parameter, set by hand. Not fitted to scores, but also not derived.
* **hardware** – set by the device limit.
* **measured on dev data** – found by looking at Dahisar/Pokaran results. Honest label: a number chosen after seeing data.

Code: `code/samf_cfog/pipeline/locate.py` (`_run`, `_check`, `_block_sig`), `code/samf_cfog/pipeline/settings.py` (`PipeConfig`, `search_lists`), `code/samf_cfog/pipelineB/ppt/dense.py` (`match_dense`, `block_agreement`), `code/samf_cfog/pipeline/variants.py` (variant `blocks_wide`), `code/samf_cfog/pipelineB/ppt/scoring.py` (the scoring rule). `code/evidence_test_demo.py` recomputes every number of section 4 and 5 with no data at all.

---

## 0. The one-paragraph version

Retrieval gives up to 75 candidate places (50 from the search, 25 from the multi-crop vote). A cheap pass orders them and the first **50** are kept. We go through them in that order. For each place we slide the whole flattened frame over a map window around the place and take the best position (CFOG correlation). Then we ask **one yes/no question about the best place so far: is the agreement of the frame's parts with it too good to be luck?** The frame is cut into a grid of non-overlapping blocks; each block is matched alone over the whole map window; a block "agrees" if it lands where the whole frame says, within the scoring tolerance. If the number of agreeing blocks would happen by chance with probability below `eps / N` = (1/3) / 50, we **answer and stop**. If we run out of places or time without reaching that, we say **no match**. The only numbers in the decision are `eps = 1/3` (from the +10/−20 scoring), `N = 50` (the number of places we can test), the tolerance (the scoring sigma), and the geometry of the map window. There is **no score threshold, no lead margin, no early-stop constant, no adaptive K.**

---

## 1. What the scoring rule demands (this is where the whole rule comes from)

Per frame: error ≤ 1σ +10, ≤ 2σ +6, ≤ 4σ +3, ≤ 8σ 0, > 8σ **−20**, "no match" 0. σ = sqrt(8² + (3·gsd)²) with gsd = max(alt, 100)/fx (`ppt.scoring.ps_sigma`).

Answering is only worth it when the expected points are positive. With a +10 for a right answer and −20 for a wrong one:

    10·(1 − p) − 20·p ≥ 0   ⇔   p ≤ 1/3

where p = probability that an answer is wrong. So we should answer only if P(right) > 2/3. That is **eps = 1/3**, derived from the scoring rule, not from data.

Two honest remarks about this number:

1. It is the most permissive reading. Not every right answer earns +10 (the measured Pokaran average over right answers is about 7 points: 94 frames at +10, 41 at +6, 24 at +3). With a 7-point average the break-even is p = 7/27 ≈ 0.26, not 0.33. So eps = 1/3 is an upper bound on what is acceptable, not a tight optimum. We use it because it follows from the rule as written (+10 / −20) and has no free parameter; a stricter value is a policy decision, not a derivation.
2. eps is the level of a *test* (the probability of answering when the place is wrong), not exactly P(wrong | answered). Bayes' rule: P(wrong | answered) = eps_actual·P(list has no truth) / P(answered). So when most frames have their truth in the list, the real wrong-answer rate is lower than eps. This helps the bound, but it also means eps alone does not fully pin down the score. The measured wrong rate is reported in section 7.

---

## 2. Stage by stage (only what happens after retrieval)

### 2.1 The list: 75 candidates → order → keep 50
* The search returns **50 places** (`max_checks`). For tile sizes ≥ 320 m the multi-crop vote adds **25** more (`k_sq`). Together 75 (`pool_mult = 1`).
* A cheap CFOG pass (`cfog_margin 0.5, cfog_scale 0.5, cfog_px 384`) only **orders** the 75 by its peak; it drops nothing. Places closer than 0.25 × tile (`merge_frac`) are merged (checked once). The first **50** are kept.
* Why 50: it is **the number of places we can afford to check**, which is what N means in the decision. It is a **choice** (limited by the time budget). A pool of 150 → 50 was tried: it raised the share of frames whose truth is in the list but also raised wrong answers, so it was rejected (a result on Dahisar/Pokaran, not a derivation).

### 2.2 Checking one place (`locate._check`, `ppt.dense.match_dense`)
For each place the flattened, north-up frame (at its own ground pixel g = h / fx) is slid over a map window read at the same ground pixel; the best shift under CFOG (oriented-gradient descriptor, zero-mean normalised correlation, FFT) is the place's answer.

* **Window size** = the frame's footprint (farthest valid pixel from the drone pixel × the largest scale) **+ 0.4 × tile size on each side** (`check_margin_frac`). 0.4 is the tile step: tiles are laid at 0.4 × size, so a retrieval hit is at most ~0.4 × size from the true position. **measured on dev data**: on Dahisar the place lies within 0.3 / 0.4 / 0.5 × size of the truth for 83 / 89 / 90 % of frames; 0.4 equals the tile step and was set by looking at that table, so it is a number chosen after seeing Dahisar data, not a derived one.
* **Heading search ±12°, scale search 0.88–1.12** (`check_rot_range`, `check_scale_range`): **choice**. They are allowances for what the spec does not tell us (the yaw / camera-mount error and the height above the ground, since altitude is given above take-off). Wider ranges cost time and add chance matches; narrower ranges risk missing the true alignment.
* **Heading and scale steps are derived per frame** (`settings.search_lists`). If the leftover turn is `d` radians (or the size is off by a fraction `d`), the farthest frame pixel moves by `reach_px × d`. The search lands within half a step of the best value, so the leftover is ≤ step/2. We want the leftover to move the farthest pixel by at most `tol_px = 3` px (the "3 × gsd" term of σ): step = 2 × 3 / reach_px, rounded **up** in count so the step is never larger. Big frames therefore get a finer search than small ones, automatically.
* **Search order** (`check_search = "climb"`): first every 2nd heading at the nominal scale, then an 8-neighbour walk over (heading, scale) toward the better score. This is a **speed choice**; offline replays of full-grid logs gave the same winning try 98.6–100 % of the time (the rest near-ties) with 40–60 % of the tries.
* Output of a check: map position (e, n), CFOG score, heading, scale, and the shift `(dx, dy)` of the frame inside the window. The CFOG score is used **only to pick the best place so far** (the highest score among checked places). It is never compared with a fixed threshold.

### 2.3 The evidence test (`locate._block_sig`, `ppt.dense.block_agreement`)
Run on the **current best place**, once per place (cached), after every check.

1. Cut the valid part of the turned frame into a **g × g grid of non-overlapping blocks** (g = 5 now). A block is used only if at least half of it is valid ground (`sm.sum() ≥ 0.5 × size`).
2. Match **every block on its own over the entire map window of the check** (`block_window = "wide"`). Note this is the same window the whole frame was searched in. No block-window number: a block has to beat every other spot of the window.
3. A block **agrees** if its best placement implies a whole-frame shift within **tol = σ / g_pix pixels** of the whole-frame shift (σ in metres, g_pix = ground pixel). Reason: an answer within 1σ is the +10 band, so "agrees to within σ" means "the block independently supports a +10 answer." This is a **choice**, not a derivation: the +6 / +3 bands would give tolerances of 2σ / 4σ (p0 4× / 16× larger, more blocks of a right place kept); nothing in the scoring rule picks between them.
4. **Null hypothesis.** If the place is wrong, a block has nothing to find and its best placement is, by assumption, a uniformly random one of its **A** placements, where A = (window height − block height + 1) × (window width − block width + 1). It agrees by luck with probability

        p0 = π · tol² / A          (area of the tolerance disc / number of placements)

5. k of the n used blocks agreeing by luck has probability `P = BinomialTail(k; n, p0) = P(X ≥ k)`, `X ~ Bin(n, p0)`. Evidence `sig = −log10 P`.

### 2.4 The decision (`locate._run`)
* **Answer and stop** as soon as `sig ≥ log10(N / eps)` with N = number of places to check (50) and eps = 1/3 → **2.176**. Equivalently `P ≤ eps/N = 0.0067`.
* Otherwise check the next place.
* At the **time budget** (8.5 s counted from the end of preprocessing) or after all places: take the best-scoring place and answer **only if its sig passes**; else **no match**.
* There are no other conditions: no minimum score, no lead over rivals, no minimum number of checks.

Why N appears: the test is run after every check, on a (possibly different) best place, up to 50 times per frame. If each test has false-alarm probability ≤ eps/N, the union bound (Bonferroni) gives P(any false alarm during the whole frame) ≤ N × eps/N = eps. That is **derived**, not tuned.

### 2.5 The position that is output
The CFOG position of the chosen place as found (pixel shift × ground pixel + window position, in the map CRS, to lat/lon with pyproj). No snapping to tiles. **No pose refinement** (the old refinement used hand-set constants and its code was removed from this repository). A least-squares block-shift fit was tried offline on Pokaran (`block_fit.py`): +13 points of 1,238 (≈ +0.007 ps) with no wrong changes; **not adopted**.

---

## 3. Why the 5 × 5 tiling is not a fitted number, and what it *does* affect

What is true:
* **Not fitted.** We never ran the pipeline at several grid sizes and kept the one with the best score. 5 × 5 came from the earlier cfog-cascade verification idea and was just taken. It does not depend on any dataset's scores, and the rule's guarantee does not depend on it (next point).
* **The false-alarm bound holds for any tiling, under the test's own assumption.** The null probability p0 is computed from each block's own placement count A, so a finer grid (smaller blocks, larger A, smaller p0) changes how many agreeing blocks are needed, not the guarantee. `evidence_test_demo.py` shows it for 3×3, 4×4, 5×5, 6×6, 8×8 (example frame: σ = 8.05 m, tolerance 26.8 px, 1700-px window): every grid needs ≥ 2 agreeing blocks, and the simulated false-alarm probability of one test is 0.00003 / 0.00011 / 0.00020 / 0.00040 / 0.00134, all below the bound 0.0067.

What is not true (so please don't claim it):
* "Any tiling gives the same result." It does not. The tiling affects **power** (how often a right place passes). Small blocks carry little texture, so each matches less reliably; big blocks give few of them. Also the independence assumption is strained when blocks are tiny and neighbouring.
* The grid size (and "a block needs ≥ half valid pixels") remains a **choice**. Its effect on score **has not been measured**: the logs hold only 5 × 5. To measure it we have to rerun the check stage at 4 × 4, 6 × 6 and 8 × 8 (hours on Colab, a pure decision-stage rerun). Until then the honest label is: *choice, sensitivity unmeasured*. The way to stand behind it is to rerun on one site, report all grids, and keep whichever is *flat*; if the result moves with the grid the claim "not a tuned number" cannot be made.

---

## 4. Worked numbers (from `evidence_test_demo.py`, an illustrative frame)

Frame at 300 m above take-off, fx = 1000 px: gsd = 0.300 m/px, σ = sqrt(8² + 0.9²) = 8.05 m, tol = 26.8 px. A 1700-px (510 m) map window, a 320-px frame cut 5 × 5 → 64-px blocks, A = (1700 − 64 + 1)² = 2.68 × 10⁶ placements:

* p0 = π · 26.8² / 2.68 × 10⁶ = **8.4 × 10⁻⁴**
* threshold: log10(50 / (1/3)) = log10(150) = **2.176**
* sig(1 block agrees of 25) = 1.68 → **below** the threshold, so one block is not enough
* sig(2 blocks agree) = 3.68 → **passes**. So two blocks agreeing by luck has P ≈ 2 × 10⁻⁴ under the assumed null.

Honest reading: under the assumed null a handful of agreeing blocks is enough, because the null is so tight (p0 ~ 10⁻³). That is exactly why the weak point below matters.

---

## 5. The weak point: the null is idealised (known, measured)

The null says a wrong place's blocks land uniformly at random. Real scenes are not like that: fields, roads, rows of buildings, and water produce look-alike structure, and the blocks of one frame are not independent of each other or of the whole-frame answer (that answer was itself chosen as the best placement of that same place). The demo's last table shows what happens if a fraction f of a wrong place's blocks agree with probability q ≫ p0: with 20 % look-alike blocks and q = 5 %, a wrong place passes with probability 0.026 per test, four times the bound 0.0067; with 40 % and q = 10 % it is 0.27.

Measured on dev data (from the calibration run that logged the evidence of every checked place): the empirical tail of wrong places is about **4× heavier than the binomial** at sig 2–3, equivalent to a shift of about 0.6 in sig (a correction that was **never applied**, so that the threshold remains derived). This is a measured, not derived, departure from the model.

Consequence: the rule is only as safe as its null is realistic. Measured outcomes on frames:

| site | frames | answered | wrong (>8σ) | no match | ps_accuracy (current) | frozen older pipeline |
|---|---|---|---|---|---|---|
| Dahisar | – | – | 4 | 95 | 0.768 | 0.825 |
| Pokaran (≤ 500 m) | 178 | 160 | 1 | 18 | 0.696 | 0.765 |

(The Pokaran table: 94 at +10, 41 at +6, 24 at +3, 1 wrong, 18 no match; 1,238 points.) Wrong answers are rare (4 and 1), so refusals are the main loss on Dahisar (42 frames whose truth is not in the list, 43 whose truth is in the list but was not reached in 8.5 s, ~10 low-contrast frames), and precision (answers landing in the +6 and +3 bands) is the main loss on Pokaran. The current pipeline scores *below* the frozen older one on both sites; its reason to exist is that it has no score-tuned constant, not that it scores higher. Changsha (third site, never used for any choice) has been run only with the *old* pipeline (0.816, 3 wrong, 82 no match); the current rule has not been run there yet.

A better threshold (about 3.0, i.e. a shift of about 0.8) would have removed 3 of Dahisar's 4 and Pokaran's 1 wrong answers. It was **found after seeing Dahisar and Pokaran**, so it is a measured number and is **not adopted**. It can be adopted only after Changsha (untouched) confirms it.

---

## 6. Where each number comes from (answer/reject part)

| number | value | label | origin |
|---|---|---|---|
| σ = sqrt(8² + (3 gsd)²) | 8–31 m | derived | scoring spec (`ppt.scoring.ps_sigma`) |
| agreement tolerance | σ / g_pix px | choice (tied to the +10 band) | σ was taken because agreeing within σ is the +10 band; 2σ or 4σ (the +6 / +3 bands) are equally defensible and give p0 4× / 16× larger but keep more blocks of a right place. Effect on score unmeasured. Fisher combination of the block distances would remove it (untested). ≥ 1 px floor |
| eps | 1/3 | derived | +10 right against −20 wrong: break-even P(wrong) = 1/3 (permissive: right answers average < 10) |
| N | 50 | derived from a choice | number of places we can check (list length 50 is a choice limited by time) |
| threshold | log10(N / eps) = 2.176 | derived | Bonferroni over the ≤ N tests of a frame |
| p0 | π tol² / A | derived (geometry) | assumes a wrong place's block lands uniformly in its A placements; **real scenes break this** |
| search window | footprint + 0.4 × tile | measured on dev data | tile step; Dahisar hit-radius table (83/89/90 % within 0.3/0.4/0.5 × tile) |
| heading / scale ranges | ±12° / ±12 % | choice | allowances for unknown yaw error and unknown height above ground |
| heading / scale steps | 2 · 3 px / reach_px | derived | leftover shifts the farthest pixel ≤ 3 px |
| grid and valid fraction | 5 × 5; ≥ ½ valid | choice | not tuned; sensitivity not measured |
| time budget | 8.5 s after preprocessing | hardware | 30 s per frame on Jetson Orin NX minus fixed costs; T4 comparisons only |
| merge / cheap-pass constants | 0.25; 0.5, 0.5, 384 px | choice | not re-derived |
| best place | highest CFOG score so far | choice | only used to pick *which place to test*; no fixed score threshold anywhere |

Things this rule contains that the old (frozen) pipeline had and this does not: score ≥ 0.10, lead ≥ 0.03 / 0.01, crop test with 0.5σ / 4 px, early stop (0.15, 0.03, 4), adaptive K (8 / 50, gap 0.04), pose refinement. All of those were hand-set numbers.

---

## 7. What has not been done (so nobody over-claims)

1. The grid sensitivity (3 × 3 … 8 × 8) is unmeasured.
2. The current rule has not been run on Changsha, the held-out site.
3. A negative control (starts moved 20 km, truth not in the circle) has not been run; it would show the rule's false-alarm rate directly where *every* answer is wrong.
4. The threshold shift for the heavy tail is measured on Dahisar/Pokaran and not adopted.
5. Jetson timings are not measured; 8.5 s was set from the T4.
6. The null's independence assumption is untested beyond the 4× tail estimate; an independent code review has not been done.

## 8. Files in this zip

* `docs/ANSWER_AND_REJECT_STRATEGY.md` – this document.
* `docs/PIPELINE_full_pipeline.md` – the whole pipeline step by step with its table of numbers (retrieval, whitening, index included).
* `code/evidence_test_demo.py` – reproduces sections 4, 3 and 5 with no data (`python evidence_test_demo.py`).
* `code/samf_cfog/pipeline/locate.py` – `_run` (list, order, check loop, decision), `_check`, `_block_sig`.
* `code/samf_cfog/pipeline/settings.py` – every constant (`PipeConfig`), `search_lists` (derived steps).
* `code/samf_cfog/pipeline/variants.py` – `blocks_wide` (the current pipeline's answer stage).
* `code/samf_cfog/pipelineB/ppt/dense.py` – CFOG, `match_dense`, `block_agreement` (the evidence test).
* `code/samf_cfog/pipelineB/ppt/scoring.py` – the scoring rule.
* `code/samf_cfog/pipeline/final.py`, `score.py` – the runner and the scorer (the only place the truth is read).
* `code/samf_cfog/pipeline/block_fit.py`, `block_fit_eval.py` – the block-shift position fit that was tested and **not** adopted.

This is a reading package: the code files are copies and need the rest of the repository (preprocessing, indexes, models) to run the full pipeline.
