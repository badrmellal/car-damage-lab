# BENCHMARK.md — the protocol

This file is the contract. Every number in `README.md` is produced by
`scripts/make_report.py` from artifacts under `runs/`, under the rules written
here. If a number cannot be traced to an artifact produced under this protocol,
it does not go in the README.

Dataset: Curacel car damage (Roboflow Universe), **16,326 images, every one of
them exactly 640×640** (train 15,166 / valid 773 / test 387; 22,006 / 1,112 / 575
boxes — a ~93/5/2 split). Task: object detection, boxes. Train is
Roboflow-augmented, which is why §3.1 runs first.

**The boxes are panel-sized, not damage-sized.** 97.3% of train boxes and 98.6% of
valid boxes are COCO-**large**; the median box covers **25.6%** of the frame. The
labels are panel-level (`front-bumper-dent`, `doorouter-dent`, `bonnet-dent`), so
an annotation is the panel, not the mark on it. Full numbers and what they retire
are in §0a; the short version is that this is panel classification with
localisation, the localisation half is geometrically easy, and the difficulty is
**classification under a 503× class imbalance** (`Major-Rear-Bumper-Dent` 8 boxes
against `front-bumper-dent` 4,025; nine classes under 250 train instances; five
with zero valid boxes and five more under 25). Elongation is a modest, symmetric
secondary axis (22.8% of valid boxes at `|log2(w/h)| ≥ 1`, 8.9% at `≥ 1.5`), and
there is effectively **no scratch-class supervision in valid** (0 boxes; 51 of
22,006 in train, 2 in test).

Three things to say before anything else, because they set the ceiling on
everything below:

- **The splits are moderate, not tiny.** Valid is 773 images / 1,112 boxes; test
  is 387 / 575. This benchmark reports the AP50 resampling interval from §3.2
  rather than asserting one here — see §0b on why no width is quoted in this
  preamble any more. It still refuses to rank models on gaps it cannot resolve.
- **`APs` and `APm` are not reportable on this dataset.** Valid holds **1** COCO-
  small box and **15** COCO-medium. Only `APl` is estimable, and this file does
  not print a size-bucket mean that averages over buckets it cannot measure
  (§3.3, §6).
- **This is not an architecture comparison.** It is a comparison of three
  *projects* — a hand-written DETR loop, the `rfdetr` package's own trainer, and
  `ultralytics` — sharing one dataset, one split, one input geometry, and one
  scorer. Section 4 says exactly which knobs that leaves unequal.

---

## 0. Correction notice — what changed when I actually measured the dataset

Two rounds of correction, both from measurement rather than rereading. The second
is the larger one and it is recorded first.

### 0a. The small/thin-object framing was wrong, and it was the headline

For several revisions this file said the Curacel export was dominated by small,
thin scratches; that `APs` was where architectures would separate; and that
thin-object IoU brittleness was the central measurement problem. Every one of
those claims was an assumption, carried unchallenged because "car damage" sounds
like it should be true. I measured the boxes with `cdlab.coco.load_coco` and
bucketed them. The framing is **refuted**, not merely overstated.

| | train | valid |
|---|---|---|
| boxes | 21,992 | 1,112 |
| COCO-small (`<32²` = 1,024 px²) | 12 — **0.1%** | 1 — **0.1%** |
| COCO-medium (`32²`–`96²`) | 588 — 2.7% | 15 — 1.3% |
| **COCO-large (`≥96²` = 9,216 px²)** | **21,392 — 97.3%** | **1,096 — 98.6%** |
| min side `<8` px | 12 | 1 |
| min side `8–16` px | 2 | 0 |
| min side `16–32` px | 21 | 2 |
| min side `≥32` px | 21,957 | 1,109 |
| median box, share of the 640² frame | **25.6%** | 25.7% |
| p95 box, share of frame | 72.3% | 71.7% |
| median `log2(w/h)` | **+0.00** | +0.13 |
| `\|log2(w/h)\| ≥ 1` (≥2:1) | 22.7% | 22.8% |
| `\|log2(w/h)\| ≥ 1.585` (≥3:1) | 5.7% | 7.6% |

*One bookkeeping note so the numbers reconcile,* and it turns out to carry a
finding rather than just arithmetic. The geometry pass counts **21,992** train
boxes while the COCO json holds **22,006** annotations — a 14-annotation (0.06%)
difference. Those 14 are **not** zero-width, as an earlier revision of this note
said: they are exactly **1×1 px**, which is what `integrity_report`'s
`w <= 1 or h <= 1` and `CocoDetection` guard 3 (`cdlab/dataset.py:87`) both catch.
Two consequences:

- **All fourteen belong to `medium-Bodypanel-Dent`, which has exactly 14 train
  annotations.** So that class's *entire* train support is 1×1-px boxes that the
  Dataset drops before the model sees them, and it has 0 valid and 0 test boxes as
  well. It is not a low-support class, it is an **empty** one — zero usable boxes in
  every split. `build_label_maps` still keeps it (it counts json annotations, not
  post-guard boxes), so the label space is 22 wide while only **21** classes can
  receive a gradient or be scored. §3.4 must render it as excluded-not-scored for
  the same reason the other four zero-valid classes are, and nothing may read its
  AP as a low score.
- **The size buckets are where the denominator actually bites.** All fourteen are
  1×1, so all fourteen land in COCO-small: `runs/config.json["stats"]["train"]["small"]`
  reads **26** (`dataset_stats` counts every annotation) against the **12** in the
  table above. Every other cell moves by under 0.1pp. Earlier text here claimed the
  reconciliation "moves no percentage"; that is true to one decimal place and
  misleading about the small row, so the count is stated both ways instead.

Both totals appear in this file; where a count is a *box measurement* it is 21,992,
where it is an *annotation count from the json* — which includes every per-class
support count — it is 22,006. `01b` is the place to assert this once.

Five consequences, each of which retires or demotes something this file used to
lead with:

1. **The labels are panel-level, so the box is the panel.** `front-bumper-dent`,
   `doorouter-dent`, `bonnet-dent`, `fender-dent` — the four largest classes and
   11,438 of 22,006 train annotations between them — name a *panel plus a damage type*.
   The median annotation covers a quarter of the image. The task is much closer to
   "which panel is damaged, and how" than to fine-grained damage detection, and
   this file's framing now says so.
2. **`APs` is not estimable; `APm` barely is.** One small and 15 medium boxes in
   valid. A `mAP over {s,m,l}` figure here is a large number averaged with two
   noise terms. Only `APl` carries signal, and §3.3 no longer prints the other two
   (§6 records the refusal).
3. **Localisation is the easy half, and the observed training curves agree.**
   Large boxes are IoU-forgiving: for the median panel box (side ≈ 324 px from
   25.6% of 640²), pulling all four edges inward by **22 px** — or pushing them
   outward by **25 px** — still clears IoU 0.75. Shrink and grow are not
   symmetric, because growing inflates the union as well as the intersection:
   shrink tolerance is `s(1−√t)/2`, grow is `s(1/√t−1)/2`. A pure translation is
   more forgiving still, `s(1−t)/(1+t)` = **46 px** at IoU 0.75 and **108 px** at
   IoU 0.5. That is why `loss_bbox` / `loss_giou` were observed converging early,
   and it is why AP75 is not expected to be the bottleneck. Any claim that
   localisation separates these models has to be *measured*, because the geometry
   argues against it.
4. **The scratch classes barely exist.** `front-bumper-scratch` 22 boxes against
   `front-bumper-dent` 4,025; `rear-bumper-scratch` 20; `doorouter-scratch` 9.
   51 of 22,006 train annotations, **0 in valid**, 2 in test. Nothing in this
   document may be justified by scratch geometry.
5. **The thinness axis survives, demoted.** Elongation is real, modest and
   symmetric about square. §3.3 keeps it as a targeted slice carrying its support
   count. It is not the dataset's defining difficulty and it is not to be
   described as "thin scratches".

**What this promotes to the headline instead:** the **class tail** (§3.4). Nine of
22 classes under 250 train instances; **five with zero valid boxes and five more
under 25** (`paint-trace` 4, `paint-chip` 7, `pillar-dent` 10, `Signlight-Damage` 14,
`Front-Windscreen-Damage` 22) — so ten of 22 classes fail this file's own 25-instance
publication guard, against a 503× imbalance. That is the measurement problem on this
dataset, and it is also the axis on which the models are most likely to separate.

**What is untouched by this correction:** the shared-harness argument (§1), the
`MIN_SCORE = 0.001` policy, the duplicate/`dupe` accounting in
`classify_errors` (§3.5 — the bug it describes is now repaired and tested, and the
argument for the `dupe` bucket is untouched), the uniform-640 resolution control at 616×616 (§0b, §4),
and the leakage audit running first (§3.1).

### 0b. The resolution and split-size assumptions were also wrong

An earlier revision of this file was written before the export was characterised.
It assumed the dataset looked like a typical Roboflow photo dump: **~1–2k images
at variable resolution and aspect ratio**, with a val split of ~150–300 images.
Both assumptions were wrong, and they were load-bearing.

Measured by loading every split with `cdlab.coco.load_coco` and counting the
distinct `(width, height)` of `coco.images.values()`:

| Split | Images | Distinct `(w,h)` | Value | Boxes |
|---|---|---|---|---|
| train | 15,166 | 1 | `(640, 640)` | 22,006 |
| valid | 773 | 1 | `(640, 640)` | 1,112 |
| test | 387 | 1 | `(640, 640)` | 575 |

Three consequences, each of which retired an argument this file used to make:

1. **The input-resolution confound is controlled, not irreducible.** Square in
   means square out for all three preprocessors, so the only residual difference
   was side length — a free parameter. §1 now holds geometry fixed and §4 no
   longer claims otherwise. The old "~1.7× pixel-count gap" was arithmetic on a
   4:3 canvas this dataset never produces.
2. **The absolute-vs-relative area critique does not apply here.** With exactly
   one image size, relative area is absolute area over a constant, so COCO's
   native 32²/96² buckets are perfectly well-defined and the custom absolute-px
   size axis earns nothing on that ground. The argument has been removed from
   §3.3 rather than softened. (It is still a correct argument about
   variable-resolution datasets — it is simply not an argument about *this* one.)
3. **The statistical-power reasoning had to be redone, not renumbered.** 773 is
   nearly 4× the 200 the old text assumed, so every conclusion derived from
   "~150–300 images" was re-derived rather than swapped. In several places the
   corrected number makes the *stated reason* wrong while the conclusion still
   stands on other grounds; those cells now lean on the grounds that survive.

What did **not** change, and is not weakened anywhere below: the **low-support
class tail** is brutal and measured (503× imbalance, 9 of 22 classes under 250
train instances, 5 with zero valid boxes). The thin-box IoU penalty is still
*correct geometry* — a 5px-wide box displaced 3px does lose most of its IoU at any
image size — but §0a shows this dataset almost never presents that case, so it is
a footnote here, not a finding. It stays only as the reason §3.3's axis is defined
on aspect ratio rather than area.

One more measured fact that turns an arbitrary choice into a principled one:
because Roboflow has **already downsampled** the export to 640×640, **640 is a
ceiling**. Training above it upsamples and only burns compute; below it discards
real signal. So "the native export resolution" is the defensible protocol anchor,
and 616 = 11×56 is the largest value at or below it that satisfies every model's
constraint.

---

## 1. What is being compared, and what is held fixed

### Compared

| Row | What it is | Why it is in the table |
|---|---|---|
| `whole-image` | one box covering the image, majority class, score 1.0 | the floor — it is what makes whatever AP50 the models score interpretable. Note this baseline is *unusually strong here*: the median GT box already covers 25.6% of the frame (§0a), so a whole-image box clears IoU 0.5 against a fair number of them. Its value is measured, not assumed, and no illustrative number is quoted for it before it is run |
| `DETR-R50` | HF `transformers`, hand-written matcher/loss (nb02) | the pedagogical reference implementation |
| `RF-DETR` | `rfdetr` package, its own trainer (nb03) | strong 2026 set-prediction baseline |
| `YOLO26` | `ultralytics` (nb04) | anchor-free conv counterpoint |
| *(next after `YOLO26`)* `DINOv3-DETR` | backbone swap in nb02's own loop | the one genuinely controlled comparison in the repo — and, given §0a, the one aimed at the actual bottleneck. Promoted ahead of SAM3 |
| *(next after `YOLO26`)* `DINOv3-kNN` | k-NN on frozen features, no training | the floor probe §3.10 wants, and per-class evidence on the tail for the price of a feature extraction |
| *(last)* `SAM3-text` | text/concept-prompted detection, boxes out | the one scoreable SAM3 row; box-prompted *masks* are not on any table (§6) |

The `whole-image` baseline row is **mandatory**. Without a floor, a portfolio
reader has no idea whether the headline is good.

### Held fixed — asserted mechanically, not claimed in prose

`scripts/make_report.py` reads every `runs/<model>/metrics_<split>.json` and
**hard-fails** if any two rows disagree on:

| Field | Value | Source of truth |
|---|---|---|
| split name | `test` for the headline, `valid` for the secondary column | `runs/config.json["splits"]` via `cdlab.coco.find_splits` |
| GT json path **and sha256** | one file per split, byte-identical for every model | recorded by `save_result` |
| image id set | `CocoData.image_ids` of that GT json, in full | `cdlab.coco.load_coco` |
| eval code | `cdlab.evaluate.evaluate()` → `pycocotools` COCOeval, `iouType="bbox"` | one call site, no per-model variant |
| score threshold policy | none before scoring; `MIN_SCORE = 0.001` | `cdlab.evaluate.MIN_SCORE` |
| max detections | `MAX_DETS = 100`, `ev.params.maxDets = [1, 10, 100]` | `cdlab.evaluate.MAX_DETS` |
| **input geometry** | **616×616 square for every model.** 616 = 11×56; the native export is uniformly 640×640, so 616 is the largest multiple-of-56 side at or below native. 56 is RF-DETR's patch/window constraint; DETR and YOLO accept it, so all three are fed byte-shape-identical tensors | measured fed-tensor shape from the §3.8 behavioural fingerprint, against `runs/config.json["short_side"] == 616` |
| coordinate frame | original image pixels (`scale_boxes` before `DetectionAccumulator.add`) | `cdlab.evaluate.scale_boxes` |
| label space | contiguous ids via `cdlab.coco.build_label_maps`, `contiguous_to_cat` on the way out | `LabelMaps` |
| reference device for every reportable number | one machine (the RTX 5080 / CUDA box) | `runs/env.json` from `cdlab.device.check_env()` |
| seed | `cdlab.device.seed_everything(seed)`, seed recorded per run | `runs/<model>/train_config.json` |
| checkpoint-selection criterion | **val AP50** via `evaluate()` on the full valid split, for every model | see §4, this is currently violated |
| threshold-selection procedure | selected on `valid`, applied frozen to `test` | §3.6 |
| pycocotools version | pinned exactly in `uv.lock` | `runs/env.json` |

**Not fixed, and cannot be** — trainer, augmentation, epoch count, and per-model
tuning effort. Each is disclosed in §4 and carries a column or a footnote.
`runs/waivers.json` holds one human-written reason string per waived field, for
**those four fields only**; the generator prints them verbatim as README footnotes
rather than silently asserting them away. Input geometry is **not** waivable — it
is a hard-fail row in the table above (see §3.8).

### Val / test discipline

`cdlab.coco.find_splits` already returns `test` and nothing currently reads it.
Under this protocol: **every** decision — checkpoint selection, resolution,
hyperparameters, thresholds, which plots to show — happens on `valid`. `test` is
scored once per model, at the end, and is the headline column. `runs/test_evals.jsonl`
logs each test evaluation; it is a **self-discipline log, not evidence** (I
control the file), and the README says so.

I do **not** publish the val-minus-test gap as a "selection overfitting" metric.
The two splits are 773 and 387 images, so the difference carries a
split-to-split sampling term whose size comes from §3.2 rather than from an
assertion here; until that interval excludes the observed gap, the gap is not
separable from noise. Both columns are shown; the difference is left uninterpreted.

---

## 2. Headline results table — column by column

Seven columns. Generated between `<!-- BENCH:START -->` / `<!-- BENCH:END -->`
markers, stamped with the git SHA, the `runs/config.json` hash, and the run
timestamp.

| # | Column | Exact source |
|---|---|---|
| 1 | **Model** | `metrics_test.json["name"]` + package name/version from `runs/env.json` |
| 2 | **Params (M)** | `bench.json["params"]["total_m"]` ← `cdlab.evaluate.count_params`. *nb03 currently omits this; `viz.plot_latency_vs_accuracy` silently falls back to 20M and prints `?M`. Must be backfilled.* |
| 3 | **AP50 test [95% CI]** | `metrics_test.json["metrics"]["AP50"]`, interval from `runs/uncertainty.json` (§3.2) |
| 4 | **AP test** | `metrics_test.json["metrics"]["AP"]` (COCO AP@[.5:.95]) |
| 5 | **AP50 valid** | `metrics_valid.json["metrics"]["AP50"]` — the selection split, labelled as such |
| 6 | **Forward ms (p50 / p95)** | `bench.json["latency"]["forward"]`, 616×616, batch 1, CUDA, from `cdlab.evaluate.benchmark_latency` |
| 7 | **End-to-end ms (p50)** | `bench.json["latency"]["e2e"]` — PIL in, boxes in original frame out, same device, same n |

**There is no "Input MPx" column.** An earlier revision had one, on the theory
that input size differed across models and the reader needed to see it. It does
not differ: every model is fed 616×616 (§1), so the cell would read `0.38 MPx` in
every row — and a constant column in a headline table is noise that implies
variation where there is none. The geometry is stated once in the caption — *"all
models: 616×616 input, verified per-model by the §3.8 fingerprint"* — and the
fingerprint stays as the **assertion mechanism**: if any model's measured fed
shape differs, the build fails rather than printing the constant.

Rules the generator enforces on this table:

- **Any AP cell whose CI overlaps another model's CI is not bolded.** No winner
  is declared on a gap the split cannot resolve. The caption states the minimum
  resolvable AP50 difference.
- **No `APs` / `APm` cells, and no size-bucket mean.** COCOeval computes them and
  they are kept in `metrics_*.json` for completeness, but the generator refuses to
  print them: valid holds 1 small and 15 medium boxes (§0a), so those cells are
  noise with three significant figures. `APl` may be printed, labelled as covering
  98.6% of valid boxes. Anything that averages the three buckets is not emitted at
  all.
- **The per-class tail table (§3.4) is not an appendix here.** Given §0a it is the
  analysis the headline is a summary of, and it is rendered adjacent to the
  headline table rather than further down the README.
- **MPS numbers never appear.** One reference device. MPS rows are for
  development only and are marked non-reportable.
- **Licensing is not a column.** It lives in `LICENSING.md` (§3.9) so it is not
  read as a benchmark outcome.
- `assert macro-mean(non-NaN per_class_ap) == metrics["AP"]` within 1e-6, or the
  build fails. `evaluate()` sets absent classes to NaN while COCOeval averages
  only over `catIds` it kept; without this assert the two can silently disagree.

---

## 3. Supporting analyses

### MUST HAVE — ship without these and the repo is not credible

#### 3.1 Split-leakage audit — runs FIRST, before any AP is published

**Shows:** whether train and valid/test contain the same source photograph under
different augmented filenames. Roboflow exports commonly emit 2–3 augmented
copies per source image (`<stem>_jpg.rf.<md5>.jpg`). If duplicates straddle the
split, every AP in the repo is inflated and every CI is centred on the wrong
number. This is the only check that can invalidate all the others.

**How:** two passes, reported separately, never summed.
1. *String pass* — group `img["file_name"]` on the substring before `_jpg.rf.`
   using `cdlab.coco.load_coco`; report stems appearing in more than one split.
2. *Pixel pass* — 64-bit dHash of each image **and its horizontal mirror**, take
   the min Hamming distance (horizontal flip is the most common Roboflow
   augmentation and a non-mirrored hash misses exactly the case this exists to
   catch). Do not pick the cut a priori: plot the full pairwise Hamming
   histogram, cut at the visible valley, then hand-audit 30 pairs at that cut and
   publish the audited precision next to the count.

Train-internal duplicates are reported separately and labelled "reduces
effective train size", not leakage. If leakage is material, the bootstrap (§3.2)
resamples **clusters**, not images.

**cdlab:** `cdlab.coco.load_coco`, `CocoData.images`. New: `scripts/leakage.py`
→ `runs/leakage.json`. Note `cdlab.coco.integrity_report` checks degenerate
boxes, out-of-bounds, crowd and missing files — it does **not** check cross-split
similarity, which is why this is a separate script.

*Licence check before committing `runs/figs/leakage_pairs.png`: the Curacel
Roboflow licence may not permit redistributing dataset images. Default to
linking image ids rather than embedding pixels.*

#### 3.2 Paired bootstrap over images

**Shows:** how much of a between-model AP gap is real and how much is which
773 valid / 387 test images landed in the split. Turns "RF-DETR beats DETR by 3.1 AP50" into
"paired delta +0.031 [−0.004, +0.068]". This is the cheapest high-signal thing
in the repo and it runs on CPU off artifacts that already exist.

**How:** *not* by setting `ev.params.imgIds` to a with-replacement list —
COCOeval deduplicates `imgIds`, so that silently scores a ~63%-unique subset and
biases AP50 downward by double digits. Instead: call `COCOeval.evaluate()` once,
keep `ev.evalImgs` (verified flat layout `[catIds][areaRng][imgIds]` with
`imgIds` innermost, `cocoeval.py:151-157`), rebuild that list per replicate by
selecting resampled image slots, set `ev.params.imgIds = list(range(n))`,
`ev._paramsEval = deepcopy(ev.params)`, then `accumulate()` + `summarize()`.

Paired form is the point: resample the image index **once** per replicate and
score every model on that same resampled set, so shared "this image is hard"
variance cancels. B ≥ 2000 for any headline interval.

Guards, because this is private-API surgery:
- `pycocotools` pinned exactly; a `scripts/smoke_test.py` case asserts the fast
  path reproduces a slow reference (loop + full COCOeval per replicate) to 1e-9
  at B=20, and that an identity resample reproduces the point estimate exactly.
- Duplicated images inject exactly-tied scores into COCOeval's global score
  sort; the tie behaviour is checked, not assumed.
- Report "fraction of replicates where A > B". It is **not** a p-value and is not
  labelled as one.

**Scope disclosure (goes in the README caption):** this interval covers
val-set resampling only. It holds the trained weights fixed and is therefore a
**lower bound** on total uncertainty. Training-seed variance is not in it.

**cdlab:** new `cdlab/uncertainty.py`; reads `runs/<model>/predictions.json`,
reuses the COCOeval path from `cdlab.evaluate.evaluate`. → `runs/uncertainty.json`.

#### 3.3 Aspect-ratio-stratified AP — a secondary slice (size axis retired, and this axis demoted with it)

**Not the headline.** An earlier revision presented this section as the dataset's
defining difficulty and the axis on which architectures would separate. §0a
retired that: 97.3% of train boxes and 98.6% of valid boxes are COCO-large, the
median box is a quarter of the frame, and there are 51 scratch annotations in 22,006
train with none at all in valid.
The analysis on which the models are expected to separate is **§3.4, the class
tail**. This section stays because the geometry claim underneath it is still true
and cheap to check, not because it is expected to carry the finding.

**Shows:** AP restricted to the elongated-box regime. COCO's `APs/APm/APl` cut on
**area**, and area is blind to elongation — a 400×8px box and a 56×56px box share
the "medium" bucket, and IoU punishes the first one far harder. That geometric
argument is sound in general and is the reason this axis is defined on aspect
ratio rather than area at all.

Its scope on *this* export is small and stated up front: elongation is modest and
symmetric — median `log2(w/h)` = 0.00 on train, 22.7%/22.8% of train/valid boxes
at `≥2:1`, 5.7%/7.6% at `≥3:1`, and only **99 of 1,112** valid boxes past
`|log2(w/h)| = 1.5`. So this is one targeted slice with 99 instances behind it,
reported with its support count and its §3.2 CI, and it is **not** described as
"thin scratches" anywhere — the scratch classes have no valid support at all.

**The absolute-vs-relative-area argument is gone, not softened.** It used to say
COCO's absolute 32²/96² cuts "measure your camera, not your objects". That is a
correct argument about variable-resolution datasets and simply not an argument
about this one: with **exactly one image size across all 16,326 images**, relative
area is absolute area divided by a constant, so the two bucketings are identical
up to rescaling and COCO's native `areaRng` is perfectly well-defined here.
Consequence: **the custom size axis is redundant with COCO's own `APs/APm/APl`** —
and, per §0a, COCO's own buckets are themselves unreportable here (1 small /
15 medium valid boxes). So the size axis is **retired on this dataset entirely**,
not demoted to a cross-check: there is nothing to cross-check against. `APl` is
reported as a single labelled number covering 98.6% of valid boxes, and no
size-bucket mean is emitted (§2, §6).

**How:** bucket edges come from **`runs/config.json["metric_choice"]["cuts"]`**,
which nb01 already computed as percentiles of the real distribution
(`min_side = [177.4, 264.5, 363.0]` px, `log_aspect = [0.227, 0.543, 0.943]`,
alongside `uniform_image_size: true`) — that file is the source of truth, not a
hardcoded ladder in this document. Note what those `min_side` percentiles say on
their own: the 25th percentile box has a **177 px** shorter side. There is no
small-object regime in this export to stratify. The earlier hardcoded
`<8 / 8–16 / 16–32 / >32` px cuts are *empirically empty* on valid
(1 / 0 / 2 / 1,109 boxes) and are retired. `cdlab.coco.dataset_stats` still supplies the underlying `widths`,
`heights`, `aspects`, `rel_areas`. Mechanically: copy the val COCO json, mark
every out-of-bucket annotation, write a tempfile, re-run
`cdlab.evaluate.evaluate()` on the already-saved `predictions.json`.

**Do not use `ann["ignore"]`.** Verified in the installed pycocotools
(`cocoeval.py:107-109`):

```python
gt['ignore'] = gt['ignore'] if 'ignore' in gt else 0
gt['ignore'] = 'iscrowd' in gt and gt['iscrowd']    # unconditionally overwrites
```

The second line discards the flag. A stratified evaluator built on it returns
the *unstratified* AP in every bucket — a wall of identical columns, failing
silently. Use `iscrowd=1`, which **is** honoured, and disclose its cost (below).

Three mandatory guards:
1. **Identity assert:** a bucket selecting all annotations must reproduce the
   unstratified AP to 1e-9. Without this the axis ships wrong.
2. Print `n_gt` in every heatmap cell; grey out cells under 25 instances.
3. No stratum number is printed without its §3.2 CI. If the CI spans more than
   the between-model gap, print the CI and no ranking.

**Disclosure carried by this axis:** `iscrowd` GT are scored with
intersection-over-detection-area rather than IoU, and detections matching them
are set `dtIg` and dropped from *both* the TP and FP columns. So a model that
emits more boxes gets more junk absorbed as "ignore". Per-stratum detection
counts and `dtIg` counts are published alongside every stratum AP so the effect
is visible. For the *size* strata, COCOeval's native `ev.params.areaRng` is used
instead — it sets `dtIg` by detection area, a rule at least symmetric across
models. There is no native mechanism for aspect ratio.

**Support guard, replacing a guard that could never fire.** The old rule was "if
the thin bucket turns out to be >80% scratch annotations, drop it". Measured,
that is impossible: valid contains **zero** annotations from any scratch class
(`doorouter-scratch`, `front-bumper-scratch`, `rear-bumper-scratch` are all absent
from valid; test has 2; train has 51 of 22,006). The elongated valid bucket is 0%
scratch, so the scratch-purity check is moot and the *real* failure mode — a
bucket with too few instances to score — was left unguarded on the size axis.

The rule is now: **any stratum with under 25 valid instances is not published.**
Measured on this split that removes every min-side bucket below 32px (1 / 0 / 2
boxes) and every COCO size bucket but `l` (1 / 15 / 1,096), leaving the
aspect-ratio slice (99 boxes at `|log2(w/h)| ≥ 1.5`) as the only reportable
geometric stratum — one slice, 99 instances, a CI wide enough that it will
usually decline to rank. Which is the honest reason §3.4 and not this section is
where the dataset-specific finding is expected to be.

#### 3.4 Per-class AP with support counts, and pooled single-class AP — **the primary analysis**

Per §0a this is where the dataset's difficulty lives and where the models are most
likely to separate: 22 classes, 503× imbalance, nine classes under 250 train
instances, five with zero valid boxes. It used to sit behind the geometry strata.
It now leads, and §2 renders it adjacent to the headline table.

The pairing that makes it readable is **pooled single-class AP next to 22-class
mAP** (both below). Pooled AP answers "was the damage found and localised" —
which, with panel-sized IoU-forgiving boxes, is the easy question. The gap between
pooled AP and 22-class mAP *is* the classification difficulty, quantified. If two
models tie on pooled AP and differ on 22-class mAP, the difference is entirely
which panel and which damage type — exactly the notebook-04 hypothesis in
`README.md`.

**Shows:** what the headline is made of. COCO mAP is an unweighted mean over
classes, so `paint-trace` (**4** valid boxes) weighs the same as `front-bumper-dent`
(**205** — the actual maximum; the old "800" was a train count leaking into a val
sentence). **Five of 22 classes have zero valid boxes** and are excluded, not
scored: `Major-Rear-Bumper-Dent`, `doorouter-scratch`, `front-bumper-scratch`,
`rear-bumper-scratch`, `medium-Bodypanel-Dent`. `medium-Bodypanel-Dent` is worse
than that — per §0a all 14 of its *train* annotations are 1×1 px and are dropped by
the Dataset, so it has no usable box anywhere and no model can be blamed for its
cell. **Five more** sit under 25 and print `UNDERPOWERED`: `paint-trace` 4,
`paint-chip` 7, `pillar-dent` 10, `Signlight-Damage` 14, `Front-Windscreen-Damage`
22. So **ten of 22 classes** fail the 25-instance guard and only 12 are scored at
all.

`runs/config.json["metric_choice"]["unrankable_classes"]` lists **17**, which is a
*different and stricter* gate — `n_val == 0` **or** bootstrap half-width above
`power_gate_halfwidth = 0.1` — and it leaves only the five largest classes
(`front-bumper-dent` 205, `doorouter-dent` 164, `rear-bumper-dent` 123,
`bonnet-dent` 102, `quaterpanel-dent` 93). Do not present 17 as confirmation of the
10; the config list is a superset, and if the two gates ever have to be quoted
together, quote both definitions with them.

**How:** join `metrics_*.json["per_class_ap50"]` (already saved) against
`runs/config.json["stats"]["valid_per_class"]` (already written by nb01). Three
cases, explicitly distinguished: `n_val = 0` (excluded, not scored),
`n_val < 25` (**UNDERPOWERED** — greyed, no winner bolded, §3.2 CI shown, which
will span half of [0,1] and that is the point), `n_val ≥ 25` (scored).

Second headline metric: **pooled single-class AP** — collapse every damage class
to one `damage` category and rescore. "Did you find the damage at all" is the
business-relevant question and it is immune to rare-class coin flips.

I do **not** publish a support-weighted mean of per-class AP. It is
non-standard, and a reader will assume it means pooled/micro AP, which it does
not recover.

**cdlab:** `cdlab.evaluate.evaluate` (`per_class_ap`, `per_class_ap50`),
`cdlab.coco.dataset_stats`.

#### 3.5 The repaired matcher — a prerequisite, and it is **done**

**Status correction: this is no longer a to-do.** An earlier revision of this
section described three live bugs in `cdlab.evaluate.classify_errors` in the
present tense. All three are fixed in `cdlab/evaluate.py:218-291` and covered by
`scripts/smoke_test.py:280-314`. §3.6 and §3.7 build on the repaired version, so
the record of what was wrong stays — the reasoning is the reason the tests exist —
but nothing below is outstanding work.

1. **No score sorting** — *fixed*. `evaluate.py:259` sorts by `-ps` before
   matching, so the highest-confidence detection gets first claim; without it, `tp`
   vs `dupe` depended on list order. `smoke_test.py:294` asserts the result is
   invariant to input order.
2. **Duplicates counted as TPs** — *fixed*. One GT and two overlapping
   predictions used to return `{"tp": 2}`, so TP could exceed `n_gt` and a model
   firing three boxes per damaged panel scored *better*. `claimed` now admits each
   GT once and a second match increments `dupe` (`evaluate.py:275-278`);
   `smoke_test.py:286-288` pins `{"tp": 1, "dupe": 1, ...}`. This mattered more here
   than on a typical dataset and still does when reading the output: with
   panel-sized boxes several near-duplicate predictions over one panel all clear
   IoU 0.5 easily, so `dupe` is the bucket where the NMS-free claim is settled.
3. **Wrong-class detections consumed the GT** — *fixed*. The `cls` branch now adds
   to `explained` but not to `claimed` (`evaluate.py:280-282`), so a wrong-class hit
   no longer suppresses a later correct-class `tp`, and `loc` is assigned on
   `best_same` — same-class IoU — so wrong-class-*and*-sloppy is filed as `cls`, not
   as a localisation error. On a dataset whose difficulty is classification (§0a)
   that was never cosmetic: it moved error mass out of the one bucket this benchmark
   most needs to read correctly.

The one definitional choice to keep quoting when the numbers are published, because
TIDE leaves it implicit: a `cls` or `loc` error **explains** a GT box (so it is not
also a `miss`) but does not **claim** it, and `miss = n_gt − |claimed ∪ explained|`.

#### 3.6 Deployable operating point

**Shows:** what the model does at the one confidence threshold you would ship.
mAP integrates over all thresholds and is therefore unshippable.

**How:** computed directly from `runs/<model>/predictions.json` + GT with the
§3.5 matcher — **not** from COCOeval's accumulated tensors. Verified reason:
`cocoeval.py:399-400` monotonises `pr` into a precision *envelope* before
sampling onto the recall grid, while `ss[ri]` (line 406) takes the *raw* score at
the same index. The `(score, precision, recall)` triple read out of
`eval["precision"]` / `eval["scores"]` is internally inconsistent, and shipping at
that score gives you a precision at or below the printed one. For an analysis
whose whole pitch is "what you would actually ship", publishing an
envelope-smoothed precision as the shipped precision is exactly the quiet
optimism this protocol exists to prevent.

Procedure, identical for every model:
- Sweep τ over ~200 points on **valid**; select by a stated rule.
- Apply the frozen τ to **test**; report the precision/recall actually achieved
  there. Selecting and reporting on the same split is the single most overfit
  cell available and this one change removes it.
- Bootstrap the *selection* (resample valid, re-select) and publish the interval
  on τ and on P/R at τ. A per-class τ from 8 positives is noise; classes under
  25 val boxes print `—`, not a number.
- Publish the F-vs-τ curve. It is more informative than its argmax and does not
  have to be trusted.
- Use F-β with β stated and justified by the recall/precision cost asymmetry, or
  report the full trade-off and decline to pick. Selecting on F1 while arguing
  that misses and false alarms cost differently is incoherent.

**Cross-model disclosure:** DETR is softmax-over-classes with a no-object slot;
RF-DETR and YOLO use sigmoid focal training, which systematically suppresses
scores. **Thresholds are not comparable across models; the precision/recall
achieved at them is.** Pair with `cdlab.viz.plot_score_distribution` so the
reader sees why. FP-per-image is reported with mean GT-boxes-per-image beside it.

The README states a *method* — "given a cost ratio R, τ would be chosen here,
and here is the recall it costs". It does **not** say "ship at τ=X" or
"auto-approve above Y". The refusal does **not** rest on split size — valid is 773
images / 1,112 boxes, not the ~150 an earlier revision claimed, and 773 would be
enough to select a pooled threshold. It rests on the two things the extra images do
not fix: the cost ratio would be **invented by me**, and the per-class support is
missing (5 of 22 classes have zero valid boxes; 5 more are under 25 — ten of 22 in
all). Publicly
recommending an auto-approval threshold for someone else's insurance pipeline off
a made-up cost asymmetry is not something this repo does.

**cdlab:** `cdlab.evaluate.box_iou_np`, `cdlab.viz.plot_score_distribution`,
`cdlab.evaluate.EvalResult.pr_curve` (for the PR *shape* only),
`cdlab.viz.plot_pr_curves`.

#### 3.7 Latency with stage-level parity

**Shows:** deployment cost, split so an architectural claim is separable from an
implementation artifact.

The current numbers cannot go in the same table and this is the first thing a
reviewer will catch. `notebooks/02_detr_pytorch.py:893` times
`model(pixel_values=..., pixel_mask=...)` — tensors already device-resident, no
preprocess, no decode, no threshold. `notebooks/03_rfdetr.py:333` times
`model.predict(pil, threshold=0.5)` — PIL decode, resize, normalise, H2D copy,
forward *and* decode, at a threshold that differs from the 0.001 used for
evaluation. Warmup also differs (10 vs 5), and DETR's `sample = (pv[:1], pm[:1])` (`02_detr_pytorch.py:892`)
is whatever the last val batch's canvas happened to be — an undocumented input
shape. (On this export that canvas is in fact deterministic, since every image is
640×640 and `collate_padded` pads nothing, so it is *accidentally* stable rather
than random — but "accidentally stable" is not a protocol, and the fixed probe
images below replace it.)

**How:** `cdlab.evaluate.benchmark_latency` already does the thing people get
wrong (`cdlab.device.sync` before stopping the clock). Call it per stage:
`preprocess` / `forward` / `postprocess`, plus one `e2e`. Then:
- Same abstraction level for every model — one `predict_image(pil) -> (boxes_xyxy_orig, scores, labels)`
  closure *I* wrote, reaching into the underlying module, so the column is not
  ranking wrapper overhead. If that is not reachable for a package, that model
  gets its own row labelled "package API (includes wrapper overhead)", not a cell
  in the shared column.
- Fixed documented probe images, ≥20 distinct ones cycled (not one cached tensor).
- Identical `n` and `warmup` for every model. H2D transfer inside the clock for
  everyone. Batch 1.
- Report p50 and p95. **Not p99** — off n=200 that is the 2nd-largest order
  statistic and is not estimable; it returns only at n ≥ 1000.
- **One row per model, at the protocol geometry (616×616).** There used to be a
  second "native" row; on a uniformly 640×640 export the two rows are the same
  measurement, so it was duplicate work defending against a difference that does
  not exist. (There is no "40% input difference" either — the untuned spread was
  640² vs 616² = **1.08×** in pixel count, and zero under the protocol.) If a
  package genuinely cannot be forced to 616, that model gets its own labelled row
  stating the shape it actually ran and the measured pixel ratio to 616².
- Decode timed at `MIN_SCORE=0.001` (the threshold the AP table uses) and
  separately at a deployment threshold, each labelled.
- One device. `cdlab.viz.plot_latency_vs_accuracy` for the Pareto front, fed
  p95, one plot per device, never mixed.

**FLOPs/GMACs are deliberately not reported** — see §6.

#### 3.8 Provenance, behavioural fingerprint, and the generator

**Shows:** that the rows were produced under the same protocol rather than
claimed to be. This is what makes every other analysis checkable.

`cdlab.evaluate.save_result` currently writes only name, metrics, per-class AP,
class names and `n_predictions`. Extend it to also record: split name, GT json
path + sha256, checkpoint sha256, predictions.json sha256 and mtime ordering
(so a stale predictions file from an earlier training run fails rather than
passes), seed, git SHA + dirty flag, versions of torch/torchvision/transformers/
rfdetr/ultralytics/pycocotools, device type and arch, resize policy, `MIN_SCORE`,
`MAX_DETS`, epochs, effective batch size, checkpoint-selection criterion, and
total training wall-clock.

Declared metadata is not enough — both notebooks' resolution strings are written
by the same author from the same config, while RF-DETR's real preprocessing
happens inside `model.predict` (letterbox vs stretch, its own normalisation
constants, its own interpolation) and nothing in this repo observes it. So also
record a **behavioural fingerprint**: run one fixed probe image through each
model's real inference entry point and record the shape, mean and std of the
tensor actually fed to the network, plus the detection count returned. That is
what **enforces the 616×616 geometry row in §1** — it is a check a string
comparison cannot make, and it is the reason the headline table can state the
geometry once in a caption instead of carrying a constant column.

`scripts/make_report.py`:
- hard-fails on disagreement in GT sha256, split, `MIN_SCORE`, `MAX_DETS`;
- hard-fails on a **geometry** disagreement, **with no waiver path.** An earlier
  revision made geometry waivable on the argument that "the DETR/RF-DETR resize
  difference is architecturally forced" and the assert would therefore fire on day
  one. That argument was false: on a uniformly 640×640 export, 616 = 11×56
  satisfies RF-DETR's multiple-of-56 constraint *and* is a legal side for DETR and
  YOLO, so all three run at 616×616 and the assert does not fire. Keeping the
  escape hatch would have invited exactly the silent drift it was built to survive.
  `runs/waivers.json` remains, for trainer / augmentation / epoch budget /
  per-model tuning only;
- refuses to emit a published table from a dirty tree; `--draft` stamps DRAFT;
- `--check` **re-runs `cdlab.evaluate` on the committed `predictions.json.gz`**
  to regenerate `metrics.json`, then compares. That verifies metrics ← predictions,
  not metrics ← a file someone could have typed. CI runs it. The accurate claim
  is "the table is generated from committed artifacts and CI fails if they
  disagree", not "proof it was never hand-typed".
- `scripts/smoke_test.py` gains: a mismatch-rejection case, a passes-with-waiver
  case, and an end-to-end run on the synthetic dataset with the resulting table
  committed — so the generator is not first exercised on real results.

**Blocking prerequisite:** `.gitignore` line 3 is `runs/`. A table "generated
from `runs/` artifacts" would be generated from files nobody who clones the repo
has. Ignore `runs/**/*.pt` and `runs/**/checkpoints/` instead; commit
`metrics_*.json`, `bench.json`, `history.jsonl`, `train_config.json`,
`config.json`, `env.json`, `leakage.json`, `stratified.json`, `uncertainty.json`,
and gzipped `predictions.json`. Also: `git init` (this is not a repo yet), commit
`uv.lock` (pyproject has floors only — `torch>=2.6` cannot reproduce anything,
while the README hand-types "torch 2.13.0 + torchvision 0.28.0"), pin weight
revisions (`revision=<sha>` to `from_pretrained`, rfdetr checkpoint URL + sha256),
add a LICENSE, and emit `runs/env.json` from `cdlab.device.check_env()` instead
of pasting versions into prose.

#### 3.9 Licensing — facts only, in `LICENSING.md`

**Shows:** what a reader has to check before using any of this commercially.
Three separate licences per model — package, **pretrained checkpoint**, and
training data — and the checkpoint one is the one people miss.

The headline fact: `ultralytics` is **AGPL-3.0**, network/SaaS copyleft, versus
`rfdetr` and the `transformers`/DETR path at **Apache-2.0**. That is a real
deployment difference no mAP column will ever show.

But this table records **facts and links, not verdicts**: `{package, resolved
version, LICENSE text URL, checkpoint licence URL, dataset licence URL, retrieval
date}`, each identifier quoted verbatim from the primary source. No
"safe for commercial use" column. Whether AGPL reaches trained weights is a
contested legal position, not something readable from a LICENSE file, and an
LLM-generated verdict with a disclaimer bolted on is still the
highest-visibility sentence in a public repo. Packages not installed are marked
"not installed, unverified" rather than filled from memory. Meta's SAM3 and
DINOv3 ship bespoke model licences — link only.

Lives in `LICENSING.md`, never in the results table, so it is not read as a
benchmark outcome.

**cdlab/scripts:** `scripts/licenses.py` via `importlib.metadata.distribution`
plus the LICENSE file shipped in each wheel.

#### 3.10 Floor and ceiling

**Shows:** whether whatever AP50 the models reach means the models are weak or the
labels are. (Earlier revisions of this file put illustrative figures — 0.40, 0.42 —
in these two cells as if measured. Per §4 no reportable model number exists yet, so
they are gone rather than hedged.)
Both are afternoon-scale and their absence damages credibility more than any
missing model.

- **Floor:** the `whole-image` baseline row (§1), plus optionally a frozen-backbone
  kNN probe (needed anyway for nb06). Both scored through the identical harness.
- **Ceiling:** re-annotate ~50 val images myself, blind, and compute box-level
  agreement against the shipped labels (IoU ≥ 0.5 matching, class agreement
  rate). That is the label-noise ceiling no model can cross. Published next to
  the results table as k/n with a Wilson interval, and explicitly marked as
  non-blind-to-the-project and by a non-expert annotator.

The ceiling matters more here than it would on a small-object dataset, because
§0a puts the difficulty in the `cls` bucket and `cls` is precisely where label
noise lives: panel boundaries are ambiguous (is that dent on the fender or the
door?), damage-type boundaries are ambiguous (`dent` vs `paint-chip` vs
`paint-trace`), and the re-annotation's **class agreement rate** is therefore the
number to read, not just the box-level IoU agreement. Both are reported. A `cls`
error against a label a second annotator would not reproduce is not a model error.

---

### NICE TO HAVE — real content, but the repo is credible without them

| Analysis | What it shows | How / cdlab | Guardrail |
|---|---|---|---|
| **Frozen-feature tail probe** (nb06, promoted) | per-class accuracy on the nine sub-250-instance classes from frozen DINOv3 features + k-NN, with **no training at all**. Given §0a this is the cheapest evidence that exists on the actual bottleneck, and it doubles as §3.10's floor probe | crop each GT box, extract frozen features, k-NN over train crops, score per class; boxes scored through `cdlab.evaluate` when run as a detector | it is a **classification** probe on GT crops, so it is not comparable to a detector's AP and must never be put in the headline table — report it as per-class accuracy with support counts beside the detectors' per-class AP50, labelled "GT-cropped, localisation given". Classes with zero valid boxes print `—`. If it beats the trained detectors on the tail while losing on the head, say so plainly: that is a representation finding, not a detection one |
| **TIDE AP-delta decomposition** | where the missing AP goes (cls / loc / dupe / bkg / miss), as *AP recovered by an oracle fix*, which is what ranks what is worth fixing | build an oracle-corrected copy of `predictions.json` per error type, re-run `cdlab.evaluate.evaluate`; matcher from §3.5 | oracle deltas are **independent, never stacked**, never summed to 100%; validated against `tidecv` on one run; compared at a matched operating point (same detections/image or same recall), not at each model's own F1 argmax; buckets bootstrapped |
| **Calibration** | whether a score of 0.7 means 70% precision; whether a shared numeric threshold is even the same operating point across models | new `calibration()` on the §3.5 matcher; equal-**mass** bins with n printed; `cdlab.viz` reliability plot next to `plot_pr_curves` | reported before *and after* temperature scaling on held-out data (post-hoc-calibrated ECE is the deployment-relevant number and far closer to an architecture property); labelled "precision vs confidence (IoU≥0.5, greedy matching, maxDets=100)", not "probability calibration"; bootstrapped bands, and if they swallow the diagonal, say the split is too small |
| **Export viability + post-export ΔAP50** | ONNX/CoreML/TensorRT pass-fail, and whether the exported graph still scores the same. The **strongest axis available**: a paired within-model delta on identical image_ids through the same `DetectionAccumulator` — pretraining, augmentation, tuning, budget and seed all cancel | export, run under onnxruntime, feed detections into `DetectionAccumulator` → `evaluate()` | parity reference must be **PyTorch CPU fp32** on the same fixed images, never MPS/CUDA, or the delta is a device measurement; toolchain versions pinned and printed; failures quoted verbatim (a quoted opset error cannot be a confounded comparison). `onnx`/`onnxruntime`/`coremltools` are **not installed** — this starts as an install-and-debug phase |
| **fp16 / INT8 PTQ** | ΔAP50 and Δlatency under quantisation | fixed 200-image calibration set from **train**, same images for every model, percentile histogram calibrator | lead with **pooled** ΔAP50 (a paired within-model delta, defensible); per-class delta published only where the CI excludes zero, always with that class's box count in the cell; state what fraction of each pipeline was actually quantised, since DETR's postprocess is Python and never quantised; fp16 on CUDA only |
| **Seed variance** | run-to-run noise from init and data order. Whether it is the same order as the between-model gaps is **unknown** on a 15,166-image train split and must be measured before it is asserted — the old claim that it was rested purely on a ~1–2k-image assumption that the export does not support | parameterise seed, `runs/<model>/seed<k>/`, aggregate | first prove reproducibility: two runs at seed 0 must land within a stated tolerance. `cdlab.device.seed_everything` sets no DataLoader generator, no `worker_init_fn`, no determinism flags, so today this would measure seed variance *plus* untracked nondeterminism. Report min/max/range, not mean±sd, until n≥5. **Do not transfer a noise floor between models** — it is a property of the loss surface and the augmentation RNG, not the dataset. If only one model is affordable, run 5 seeds on it and say it is not known to bound the others. For `rfdetr`/`ultralytics`, verify the package actually exposes a seed and record which RNG it controls, or write "seed not controllable through the package API" |
| **Data saturation curve** | "should I pay to label more images" — more valuable to a deployer than a 1.4-point gap. Frame the decision against the **real** base: 2,000 more on top of 15,166 is **+13%**, not a doubling | nested class-stratified subsets over duplicate **clusters** (§3.1), `runs/<model>/frac<f>/` | **one model, ≥3 seeds, titled as a dataset property** — not a cross-model comparison. The old "left half is really convergence" objection is much weaker than it looked: the curve runs over subsets of a **15,166**-image train split, so even the 10% point is ~1,517 images — larger than the entire dataset that objection assumed existed — and is a genuine data-efficiency measurement, not a convergence artifact. Train to early-stop on val AP50 and report achieved epochs/steps per point. Rare classes marked "undefined below 25%". If seeds are unaffordable, do not publish it |
| **Cost to reproduce** | wall-clock and GPU-hours to reach an absolute AP50 target fixed once in `runs/config.json` | periodic eval hook → `runs/<model>/history.jsonl` `{step, epoch, wall_clock_s, val_AP50, peak_mem_gb, lr}` | titled "cost to reproduce each result with that project's own recommended recipe". It ranks **projects, not designs** (§4). Target never defined as "% of best across models" — that moves when a model is added. Eval time excluded from the clock and logged separately, identical cadence in steps. If per-epoch AP is unobtainable through `rfdetr`'s API, show DETR's curve alone titled "is DETR converged at the cutoff?" — a dense curve against three dots is worse than no chart |
| **Corruption robustness** | AP50 retention under JPEG q∈{75,50,30,15}, motion blur, low light + Poisson noise, and specular glare on glossy paint | corrupt at original resolution *before* `cdlab.dataset.eval_transforms`, write once to `data/corrupt/`, reuse `evaluate()` verbatim (photometric corruptions leave GT unchanged) | see §4 — irreducible. Titled "robustness of each model as trained by its own package, default augmentation included", with each model's train-time augmentation list printed in its row. Absolute corrupt AP50 published alongside retention, never retention alone. Perspective/off-angle dropped from the headline matrix, on the reason that survives §0a: warping does not produce the correct axis-aligned box for the warped panel, so the GT is silently wrong. (The old second reason — "it hits thin scratches hardest" — is withdrawn; there are 51 scratch annotations in 22,006 train and none in valid.) |
| **Cold start** | fresh-process time to first detection | `scripts/cold_start.py` per model in a subprocess, `runs/<model>/coldstart.json` | publish a shared "import torch only" row and express each model as a delta over it, since the common constant dominates. `HF_HUB_OFFLINE=1` with a warm cache or you are timing wifi. Titled "Python process cold start, dev hardware", kept out of any table containing accuracy |
| **Failure gallery** | four deterministic panels: most-missed, most-hallucinated, largest cross-model disagreement, suspected label errors | move nb02/nb03's existing ranking into `scripts/make_report.py` off `predictions.json`; `cdlab.viz.compare_gt_pred`, `cdlab.viz.draw_boxes` | panels selected at each model's own §3.6 operating point or at matched recall — **never at a shared 0.5**, which ranks calibration, not disagreement. Secondary sort on `image_id` (ties currently resolve by loader order). The label-error panel is retitled "suspected label errors surfaced by model X" and makes no ceiling claim — the ceiling comes from §3.10's model-independent re-annotation. Same dataset-licence check as §3.1 |
| **AP vs IoU threshold** | localisation tolerance — and, given §0a, the cheapest direct test of the "localisation is the easy half" claim: if `AP75 − AP50` is small and near-identical across models, localisation is not separating them and the notebook-04 hypothesis survives | needs `_precision` persisted — `save_result` currently drops it; add `np.savez_compressed(runs/<m>/precision.npz, ...)` while editing `evaluate.py` | only for classes above ~50 val instances, with n printed. Converted to a dataset-specific x-axis, **restated for panel-sized boxes**: for the median box (side ≈ 324 px, 25.6% of a 640² frame) IoU 0.75 tolerates all four edges being off by ~22 px, and IoU 0.5 by ~47 px. The old "for the median scratch, ~1.8px" figure was computed on a box size this dataset does not contain and is withdrawn. Shade the §3.10 annotator-jitter band on it: above the band the model is the limit, inside it the labels are — and on this dataset the band is expected to swallow most of the curve, which is itself the finding |

---

## 4. Confounds and limitations

Written in the first person because these are my choices and my exposure.

**The models are made to see the same pixels, and the protocol asserts it.**
This entry used to head the confound list. It has been demoted to a *controlled*
variable and its substance now lives in §1's held-fixed table; it is kept here
only to record what the earlier claim was and why it was wrong.

The export is **uniformly 640×640** — every one of the 16,326 images, in all three
splits, with exactly one distinct `(width, height)` per split. Square in means
square out, so all three preprocessors resize a square to a square:

- `cdlab.dataset.eval_transforms` resizes to the protocol short side from
  `runs/config.json` (`short_side: 616`); `max_size=1024` **never binds**, because
  it can only bind on a non-square image. And because every image in a batch has
  identical dimensions, `collate_padded` **pads nothing** — that path is dead code
  on this dataset. (The old text said "short side 640… up to ~655k px", which was
  a 640×1024 canvas this dataset never produces, and it was stale against
  `runs/config.json` besides. `cdlab/dataset.py:143` still has 640 as a *default*;
  the notebooks pass `cfg["short_side"]`.)
- `notebooks/03_rfdetr.py:131` computes
  `RESOLUTION = int(round(cfg["short_side"]/56))*56`, i.e. `round(616/56)*56 = 616`
  **square** — it reads the protocol `short_side`, **not** the native 640, and the two
  only coincide because `round(640/56)*56` also lands on 616. Quote the version the
  code actually computes; `docs/CUDA_5080.md` §5 already does. 640→616 is an isotropic 0.9625 scale on **both** axes, so **aspect
  ratio is exactly preserved** — there is no distortion, for any image in any
  split. RF-DETR's square constraint costs nothing here.
- YOLO letterboxes to a 32-multiple square; on an already-square input the
  letterbox adds **no padding bars**, so YOLO's geometry is a plain square resize,
  identical in kind to the other two.

So the only residual difference was **side length** — 640² vs 616², a **1.08×**
pixel-count gap, not the "1.7×" an earlier revision quoted from a 4:3 canvas that
does not exist here. And side length is a free parameter: **56 is RF-DETR's
patch/window constraint**, and 616 = 11×56 is the largest multiple of 56 at or
below the native 640, which DETR and YOLO both accept. Pinning all three at
616×616 makes the fed tensors **byte-shape-identical** and the pixel-count gap
**exactly zero**. 640 is a *ceiling*, not a target: Roboflow already downsampled
to it, so training above it upsamples and wastes compute while below it discards
real signal — which is what makes the native resolution a principled anchor.

The README's claim that **"input resolution is a protocol decision, fixed once in
`runs/config.json`"** is therefore **true, and restored** — `short_side: 616`,
with `metric_choice.uniform_image_size: true` alongside it — and it is asserted
mechanically by the §3.8 behavioural fingerprint, not taken on my word. Every AP
delta in this benchmark is a **checkpoint-plus-training-recipe delta at fixed
input geometry**, not an architecture delta; the unequal knobs that remain are
trainer, augmentation, budget and tuning, all below.

The aspect-ratio stratum (§3.3) is **not** affected: the resize is isotropic, so
log-aspect is invariant and no box gets thinner relative to its length. The old
"squashed ~25% thinner in RF-DETR's input" claim presupposed a 4:3 source and is
withdrawn. Bucket migration under the resize is **exactly zero, by construction,
not by measurement**: the cuts are frozen in export px and the protocol resize is
one global factor (`protocol_resize_factor: 0.9625`) applied to every image, so no
box can cross a boundary. The earlier "measured bucket migration is 3.2% of
annotations (`runs/config.json`)" sentence is withdrawn twice over — it
contradicted that geometry, and the key it cited (`bucket_migration_under_resize`)
**does not exist** in `runs/config.json`; `notebooks/01b_metric_choice.py:869-873`
deliberately stopped writing it, on the grounds that the only value it could hold
is 0.

**And a bigger point about resolution that only §0a makes visible:** the 640-vs-616
question is close to *irrelevant* to accuracy on this dataset, and earlier
revisions of this file treated it as load-bearing because they believed there were
thin scratches whose survival depended on pixel count. There are not. At 616 the
25th-percentile box still has a **171 px** shorter side (177 × 0.9625), and valid
contains **1** annotation under 8 px min side, **0** in 8–16 px, 2 in 16–32 px and
1,109 above 32 px. Nothing in this export is at risk of being resized out of
existence. 616 is still the right protocol value — it is the largest multiple of 56
at or below the native export, so it neither upsamples an interpolation nor
discards signal, and it makes the three fed tensors byte-shape-identical, which is
what the §3.8 fingerprint asserts. But the justification is *parity and not
upsampling*, not "small objects need the pixels", and the "models collapse below
16px min-side" sentence is withdrawn outright: it cannot be reported on this split
at all.

**I am comparing training recipes, not architectures.** `nb02` is a hand-written
loop: AdamW, OneCycle, clip 0.1, no EMA, no `channels_last`, no `torch.compile`,
and `cdlab.dataset.train_transforms` deliberately excludes mosaic.
`notebooks/03_rfdetr.py:179` calls `model.train(...)` and hands `rfdetr`'s
production trainer the LR schedule, warmup, EMA, augmentation, loss weights *and
its own best-checkpoint selection*. `ultralytics` will bring mosaic, HSV jitter,
auto-batch and its own warmup. Pinning the epoch count fixes one of roughly eight
differing knobs; the residual is a package-vs-hand-written-loop gap and removing
it would mean reimplementing two trainers. If I published "DETR needs 4× the
wall-clock" it would read as an architecture claim and it would be false —
Deformable-DETR converges roughly 10× faster with the same set-prediction
formulation. So the cost-to-reproduce analysis is titled as a comparison of
projects, and `runs/<model>/train_config.json` lists every knob I know differs.

**Checkpoint selection is currently asymmetric, and that one is my fault.**
`notebooks/02_detr_pytorch.py:576-577` saves `best.pt` on lowest val loss — computed
on `val_loss(model, val_loader, max_batches=25)` (`02_detr_pytorch.py:550`), i.e. the first 25 batches in
loader order, a partial and order-dependent slice — while `rfdetr`'s trainer
selects its best checkpoint on val mAP. Selecting directly on the reported metric
is a free advantage of unknown size, worth plausibly several AP points, and it
survives every other fix. DETR's val loss and val AP50 also decouple: the loss
keeps falling while AP plateaus. Both are fixed before any number ships — full
valid split, selection on val AP50 via `evaluate()` for every model — which is
also why the headline column has to be `test`.

**Training budget is currently a function of which laptop ran the notebook.**
`notebooks/02_detr_pytorch.py:456` sets `EPOCHS = 8 if DEVICE.type == "mps" else 50`
— an earlier revision of this line said 12, which matches no revision of the file and
contradicted both `README.md` and `docs/CUDA_5080.md` §4, which describe the 8-epoch
MPS attempt. `notebooks/03_rfdetr.py:134` hardcodes 30; effective batch is 16 via
grad-accum in nb03 (`03_rfdetr.py:133`) and `cfg["batch_size"]` in nb02. A DETR row
produced at 8 epochs is a **lower bound on DETR, not a DETR result**. One reference device (the 5080), one
budget policy stated in `runs/config.json`, matched effective batch, and MPS rows
marked non-reportable.

**My confidence intervals are a lower bound on my uncertainty.** The §3.2
bootstrap resamples images with the trained weights held fixed. It does not
include seed variance, whose magnitude relative to this term is **unmeasured** — I
used to assert it was plausibly the larger one, but that rested on a ~1–2k-image
dataset assumption the 15,166-image train split does not support.
Unless the seed study lands, the honest sentence is "training-seed variance
is not measured; each row is one training run", and I write exactly that rather
than letting a tight-looking interval imply otherwise.

**The bootstrap assumes val images are independent, and Roboflow exports often
break that.** Near-duplicates *inside* val make the interval too narrow — the one
direction that makes the method actively harmful, because I would then declare a
difference significant using a technique sold as conservative. That is why §3.1
runs first and why the resample unit becomes the duplicate cluster if leakage is
material.

**The test split is exactly half the size of valid** — 387 images / 575 boxes vs
773 / 1,112. No hedging needed; it is a countable fact, and "probably smaller than
valid" was a guess where a count was available. Its interval is correspondingly
wider, and that interval is **measured in §3.2, not asserted here** — the old
"cannot resolve 3–4 point gaps" figure was derived from a ~150–300-image
assumption and has to be re-derived at n = 387 rather than restated. Test is the
headline because it is the only unselected split I have; the minimum resolvable
AP50 difference at n = 387 goes in the caption as a measured number.

**The stratified and per-class numbers are noisier than the headline they slice.**
Valid holds **1,112** boxes (not the ~460 an earlier revision claimed) — but the
corrected number does not rescue the geometric axes, it changes the failure mode.
The boxes are not spread over the strata the size axis assumes: min-side
`<8 / 8–16 / 16–32 / >32` px = **1 / 0 / 2 / 1,109**, and COCO
small/medium/large = **1 / 15 / 1,096**. Under this file's own "grey out cells
under 25 instances" guard, **the size axis is not reportable on valid at all** —
every bucket but the largest fails it, which is why §3.3 retires it rather than
demoting it, and why §2 refuses `APs`/`APm` cells. Only the aspect-ratio axis has
usable support (**99** boxes at `|log2(w/h)| ≥ 1.5`), and even that carries its CI
or prints nothing. Every published cell carries its support count and its §3.2 CI,
and cells under 25 instances are greyed with no winner bolded. Publishing a stratum
table without intervals is publishing noise at higher resolution.

**And the analysis §0a promotes is the noisiest of all, which is the honest
tension in this benchmark.** The class tail is where the difficulty is *and* where
the support is thinnest: five classes have zero valid boxes, five more are under
25 — ten of 22 fail the guard, and only 12 are scored at all. So the axis that matters most is the one this protocol can say least about on
a single 773-image val split. I do not resolve that by reporting the tail without
intervals. I report it with intervals wide enough to decline a ranking, name the
support in every cell, and add the pooled single-class AP (§3.4) as the one
tail-immune headline — plus the frozen-feature probe, which at least gives the
tail classes a second, cheaper measurement.

**Robustness measures package augmentation, not architecture.** `ultralytics`
trains on mosaic, HSV jitter, blur and RandomPerspective by default;
`cdlab.dataset.train_transforms` gives DETR photometric distort, zoom-out, IoU
crop and hflip and *deliberately* no mosaic; `rfdetr`'s augmentation is whatever
its trainer ships and this repo neither sets nor inspects it. So YOLO will win the
perspective and much of the photometric row because it trained on those exact
transforms, and equalising would mean abandoning the "package as shipped"
premise the rest of the benchmark rests on. I keep the analysis and print each
model's train-time augmentation list beside its retention number, which turns the
confound into the finding. The result worth chasing is **specular glare on glossy
paint**, if it holds across all three: glare erases the shading cue that
distinguishes a dented panel from an undamaged one, and on panel-level labels that
is a *classification* attack, not a localisation one — which is exactly the
bottleneck §0a identifies. (An earlier revision framed this as
"glare-destroys-scratches". Withdrawn with the rest of the scratch framing: 51
scratch annotations in 22,006 train, none in valid, so nothing about scratches is measurable
here.)

**This file is partly prospective — but the dataset facts are not.** The dataset
is downloaded and characterised: `data/cardamage-v1-coco/{train,valid,test}` all
exist with their COCO jsons, uniformly 640×640, 15,166 / 773 / 387 images and
22,006 / 1,112 / 575 boxes, with `runs/config.json` written by nb01 carrying real
`stats` and a `metric_choice` block computed from the data. The repo **is**
initialised (`.git/` exists), and `runs/detr/best.pt` exists from a development
run. That measurement is what makes the corrections in §0a and §0b corrections rather than
provisional guesses.

What is still prospective: **no reportable model number has been produced on the
reference device**, and `rfdetr`, `ultralytics`, `onnx`, `onnxruntime` and
`coremltools` are still not installed. Any magnitude quoted before the first real
run on the reference device is from a synthetic stand-in and is labelled as such.

**The re-annotation ceiling is non-blind and by a non-expert.** I labelled it,
I know what the models predict, and I am not a vehicle damage assessor. It is a
rough ceiling, reported as k/n with an interval, and it is not an inter-annotator
agreement study.

---

## 5. Reproduction

```bash
cd /Users/Apple/Desktop/Projects/my-agent/car-damage-lab

# 0. environment — asserts the torch/torchvision pair and prints the device
.venv/bin/python scripts/smoke_test.py

# 1. data + config + stats  (needs ROBOFLOW_API_KEY; writes runs/config.json)
export ROBOFLOW_API_KEY=...
.venv/bin/python notebooks/01_data.py

# 2. leakage audit — BEFORE any model number is believed
.venv/bin/python scripts/leakage.py            # -> runs/leakage.json

# 3. train + evaluate each model on the reference device
.venv/bin/python notebooks/02_detr_pytorch.py  # -> runs/detr/
.venv/bin/python notebooks/03_rfdetr.py        # -> runs/rfdetr/
.venv/bin/python notebooks/04_yolo26.py        # -> runs/yolo26/

# 4. offline re-scoring — no GPU, seconds of CPU, all off predictions.json
.venv/bin/python scripts/uncertainty.py        # -> runs/uncertainty.json
.venv/bin/python scripts/stratified.py         # -> runs/stratified.json
.venv/bin/python scripts/operating_point.py    # -> runs/operating_point.json
.venv/bin/python scripts/licenses.py           # -> LICENSING.md

# 5. regenerate README table + figures from artifacts only
.venv/bin/python scripts/make_report.py        # rewrites the BENCH markers
.venv/bin/python scripts/make_report.py --check   # what CI runs
```

Step 4 needs no model and no GPU. `MIN_SCORE = 0.001` means every
`predictions.json` retains the full low-confidence tail, so uncertainty, strata,
operating points and error decomposition are all pure re-scoring of committed
artifacts. That is the cheap 80% of this protocol, and it is why the artifacts —
not the checkpoints — are the thing worth committing.

Reproducible **given** the pinned dataset version and weight shas. CI runs the
smoke test and `make_report.py --check` only; the dataset download needs a
Roboflow API key, so no CI can reproduce the pipeline end to end, and the README
says so rather than implying otherwise.

---

## 6. Deliberately not measured

| Not measured | Why |
|---|---|
| **FLOPs / GMACs** | A protocol resolution **does** exist (616×616 fixed, §1), so GMACs are perfectly countable — the old "no protocol resolution to count at… swinging ~40% between 640×640 and 640×1024" justification was simply wrong: `eval_transforms` gives every image the *same* `H,W`, `collate_padded` pads nothing, and no 640×1024 case exists in this dataset. They are still not reported, on the reasons that survive: a poor latency proxy for exactly these architectures (deformable/multi-scale attention is gather-bound; NMS-free decode costs real ms and zero FLOPs), `FlopCounterMode` cannot see `rfdetr`/`ultralytics` numpy postprocess at all, and the number is device-invariant so it validates nothing about an MPS-vs-CUDA gap. Params-only. |
| **Peak memory on MPS** | `torch.mps.driver_allocated_memory()` is a monotone process-wide caching-allocator high-water mark. It never comes down, so polling it measures cumulative allocator growth contaminated by everything already executed, not a per-forward peak. CUDA-only, via `reset_max_memory_allocated` in a fresh subprocess, and only as nice-to-have. |
| **fp32/fp16 artifact size** | params × 4 and × 2 — a restatement of `count_params`. Only exported/INT8 artifact sizes carry information. |
| **"Instance-weighted mAP"** | Non-standard, and a support-weighted mean of per-class AP does not recover the pooled/micro AP a reader will assume it means. Replaced by pooled single-class AP (§3.4). |
| **Throughput at the saturating batch** | On MPS unified memory there is no clean OOM — it degrades into swap. And the saturating batch on a 36–128 GB M3 Max answers no question anyone deploying this has. Fixed batches {1, 4, 8} instead. |
| **p99 latency** | Not estimable at n=200 (2nd-largest order statistic). Returns at n ≥ 1000. |
| **Jetson / iPhone absolutes** | Nothing here runs on either. M3 Max and 5080 numbers do not transfer in rank order to an 8 GB Orin or an A-series NPU, and I will not imply they do. The latency section is titled "relative ranking on dev hardware". |
| **A "safe for commercial use" verdict** | That is legal advice with a disclaimer bolted on. Whether AGPL-3.0 reaches trained weights is a contested position, not a fact readable from a LICENSE file. Facts and links only (§3.9). |
| **A recommended deployment threshold** | A public repo does not tell an insurer to auto-approve claims above τ derived from an **invented cost ratio** — that is the load-bearing objection, and it survives any n. (Valid is 773 images / 1,112 boxes, not the "~150" an earlier revision cited; the extra images do not manufacture a cost asymmetry, and 5 of 22 classes still have zero valid boxes.) The *method* is published; the recommendation is not. |
| **Val-minus-test gap as a selection-overfit metric** | Not identifiable at n = 773 valid vs 387 test without the §3.2 interval to bound the split-sampling term, and I will not publish a difference whose noise floor I have only guessed at. (The "a 4-point gap is indistinguishable from zero" figure came from a ~150–300-image assumption and is not restated.) Both columns shown, the difference left uninterpreted. |
| **Cross-model data-efficiency curves** | **Cost, not confounding.** N models × M fractions × ≥3 seeds on a 15,166-image train split is beyond the compute budget. The old justification — "at 10% of the train split DETR sits near AP 0 under any budget, so the left half measures convergence" — is withdrawn: it assumed a ~1.2k-image train split, and at the real size 10% is ~1,517 images, plenty to train a non-degenerate DETR. Kept as a single-model saturation question (§3, nice-to-have). |
| **`APs` and `APm`, and any mean over the size buckets** | Not estimable. Valid holds **1** COCO-small box and **15** COCO-medium against 1,096 large (§0a). COCOeval still computes them and they stay in `metrics_*.json`, but the generator will not print them, and it will not print an `AP{s,m,l}` mean that hides two unmeasurable terms inside one number. `APl` may be printed, labelled as covering 98.6% of valid boxes. An earlier revision of this file made `APs` the axis on which architectures were expected to separate; that was an assumption about the data, and it was wrong. |
| **Any claim resting on scratch geometry or thin-object localisation** | 51 scratch annotations in 22,006 train, **0** in valid, 2 in test; 97.3% of train boxes are COCO-large and the median covers 25.6% of the frame. The thin-object IoU argument is correct geometry and has no instances here to apply to. Every sentence in this repo that leaned on it has been withdrawn rather than hedged (§0a). |
| **Damage-extent or scratch-geometry masks from SAM3** | Box-prompted masks have no mask ground truth here, so they are unscoreable — and worse, the prompt is a **panel-sized box** (median 25.6% of the frame), so what SAM3 returns is a panel mask, not the damage region. Prompting a panel box and presenting the mask as damage extent would be a claim the data cannot support. SAM3 keeps one scoreable row — text/concept-prompted *detection*, boxes out, through the shared harness — and everything else about it is qualitative and labelled as panel segmentation. |
| **A single "winner"** | With intervals this wide the table's job is to show which differences the data can resolve. Where CIs overlap, no row is bolded. |
