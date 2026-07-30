# car-damage-lab

DETR → RF-DETR → YOLO26 → DINOv3 → SAM3 on the Curacel car-damage dataset,
in PyTorch, locally, with one shared evaluation harness so the comparisons
actually mean something.

---


## The one structural change

Everything model-specific goes through `cdlab/evaluate.py`.

DETR, RF-DETR, YOLO26 and SAM3 each ship their own `val` routine, and **their
numbers are not comparable** — they differ in resize policy, score threshold,
max detections, crowd handling, and which split they actually evaluate. If you
compare their self-reported mAP you are comparing evaluation code.

The enforced protocol:

- one ground-truth COCO json, one set of `image_id`s, every model;
- predictions submitted in **original image coordinates**;
- **no score threshold before mAP** (`MIN_SCORE = 0.001`). Thresholding at 0.5
  first is the single most common way people accidentally report a 10–20 point
  deficit — COCOeval needs the low-confidence tail to trace the PR curve;
- 100 detections per image max.

Input resolution is a *protocol* decision, declared once in `runs/config.json`,
not a per-model knob you tune.

**And here it can be made equal, which an earlier revision of this file denied.**
The export is uniformly **640×640** — every one of the 16,326 images, in all three
splits — so square in means square out and all three preprocessors resize a square
to a square: DETR's aspect-preserving resize has no aspect to change, RF-DETR's
square constraint costs nothing, and YOLO's letterbox adds **zero padding**. The
only residual difference is side length, and `short_side: 616` = 11×56 is the
largest multiple of 56 (RF-DETR's constraint) at or below the native 640, so all
three are fed byte-shape-identical 616×616 tensors. Input resolution is therefore
a **controlled** variable, not an irreducible confound, and the old "~1.7× pixel
count gap on a 4:3 photo" was arithmetic on a canvas this dataset never produces.
The measured megapixels fed to each model are still reported as a table column.
640 is a *ceiling*: Roboflow already downsampled to it, so training above it
upsamples an interpolation. See `BENCHMARK.md` §4.

---

## What this dataset actually is — measured, not assumed

**Correction, and it reorders the whole roadmap.** For several revisions this
README described the Curacel export as a small-object problem: long thin
scratches, `APs` as the axis where architectures would separate, thin-object IoU
brittleness as the central measurement difficulty. That was an assumption
inherited from the phrase "car damage" and never checked. I checked it by loading
every split with `cdlab.coco.load_coco` and bucketing the boxes. **It is false.**

| | train | valid |
|---|---|---|
| boxes | 21,992 | 1,112 |
| COCO-small (`<32²` = 1,024 px²) | 12 — 0.1% | 1 — 0.1% |
| COCO-medium (`32²`–`96²`) | 588 — 2.7% | 15 — 1.3% |
| **COCO-large (`≥96²` = 9,216 px²)** | **21,392 — 97.3%** | **1,096 — 98.6%** |
| min side `≥32` px | 21,957 of 21,992 | 1,109 of 1,112 |
| median box, share of the 640² frame | **25.6%** | 25.7% |
| p95 box, share of frame | 72.3% | 71.7% |
| `\|log2(w/h)\| ≥ 1` (≥2:1) | 22.7% | 22.8% |
| `\|log2(w/h)\| ≥ 1.585` (≥3:1) | 5.7% | 7.6% |

(The geometry pass counts 21,992 train boxes against the 22,006 annotations in the
COCO json. The 14 dropped are **not** zero-width — they are exactly 1×1 px, which
is what `integrity_report`'s `w <= 1 or h <= 1` and `CocoDetection` guard 3 catch —
and **all fourteen are `medium-Bodypanel-Dent`, that class's entire train support**;
see the tail bullet below. Because all fourteen are 1×1 they all sit in the
COCO-small bucket, so this is the one row where the denominator matters:
`runs/config.json["stats"]["train"]["small"]` reads **26**, since `dataset_stats`
counts every annotation, against the 12 above. The other rows move by <0.1pp.
`BENCHMARK.md` §0a keeps the bookkeeping.)

The class names explain it. `front-bumper-dent`, `doorouter-dent`, `bonnet-dent`,
`fender-dent` are **panel-level labels** — the box is drawn around the whole
panel, not around the damage mark. The median annotation covers a quarter of the
image. So the task is much closer to *"which panel is damaged, and how"* — panel
classification with localisation — than to fine-grained damage detection.

Five consequences, and they are what the roadmap below is now ordered by:

- **`APs` is not estimable and `APm` barely is.** Valid contains **1** small box
  and **15** medium boxes. Reporting a mean over buckets that cannot be estimated
  is not conservative, it is misleading. Only `APl` carries signal.
- **Localisation is the easy half.** Large boxes are IoU-forgiving: for the median
  panel box (side ≈ 324 px, from 25.6% of 640²), pulling all four edges inward by
  **22 px** or pushing them outward by **25 px** still clears IoU 0.75. The two
  numbers differ because growing the box inflates the union as well as the
  intersection — shrink is `s(1−√t)/2`, grow is `s(1/√t−1)/2`. A pure translation
  is even more forgiving: **46 px** at IoU 0.75, `s(1−t)/(1+t)`. That is why
  `loss_bbox` / `loss_giou` were observed converging early, and why AP75 will not
  be the bottleneck.
- **Classification is the hard half**, under a **503×** imbalance over 22 classes.
  Nine classes have under 250 train instances; several are single-digit
  (`Major-Rear-Bumper-Dent` 8, `doorouter-scratch` 9, `medium-Bodypanel-Dent` 14),
  five have **zero** valid boxes, and five more sit under 25 valid boxes
  (`paint-trace` 4, `paint-chip` 7, `pillar-dent` 10, `Signlight-Damage` 14,
  `Front-Windscreen-Damage` 22). This is the real story of this dataset.
- **`medium-Bodypanel-Dent` is not a low-support class, it is an empty one.** All
  14 of its train annotations are the 1×1-px boxes above, so `CocoDetection`
  guard 3 (`dataset.py:87`) drops every one of them; it has 0 valid and 0 test
  boxes too. It still occupies a contiguous label id — `build_label_maps` counts
  json annotations, not post-guard boxes — so the label space is 22 wide while
  only 21 classes can ever receive a gradient or be scored. Not a reason to
  renumber; a reason not to read its AP as a low score.
- **The scratch classes barely exist.** `front-bumper-scratch` 22 boxes against
  `front-bumper-dent` 4,025; `rear-bumper-scratch` 20; `doorouter-scratch` 9.
  51 scratch annotations in 22,006, and **zero** in valid (2 in test). The thin
  objects the old framing was built around are not in the data at all.

Elongation is real but modest and symmetric — median `log2(w/h)` = 0.00, 22.7% of
train boxes at ≥2:1, 5.7% at ≥3:1. An aspect-ratio stratum is still worth
reporting *with its support count*. It is not the headline, and it must not be
described as "thin scratches". What survives from the old framing unchanged: the
low-support class tail, the shared eval harness, `MIN_SCORE = 0.001`, the
repaired duplicate/`dupe` accounting in `classify_errors` (`BENCHMARK.md` §3.5), and
the 616×616 resolution control.

---

## Layout

```
cdlab/
  device.py     device pick + the torch/torchvision mismatch detector
  coco.py       COCO parsing, the three label spaces, stats, integrity report
  dataset.py    the Dataset with all six guards, v2 transforms, DETR collate
  viz.py        every plot: boxes, stats, live loss, attention, PR, comparison
  evaluate.py   the shared COCO mAP harness + TIDE error split + latency
notebooks/
  01_data.py           get it, distrust it, look at it
  02_detr_pytorch.py   DETR with a hand-written loop, matcher and loss
  03_rfdetr.py         the production DETR, same harness
scripts/
  py2ipynb.py    percent-format .py -> .ipynb
  coco2yolo.py   COCO -> YOLO from the same source files
  smoke_test.py  no download, no API key, ~40s
```

`smoke_test.py` builds a synthetic Roboflow-shaped dataset (with a placeholder
category, a grayscale image, an annotation-free image, a zero-width box and an
out-of-bounds box) and asserts every guard fires. It also checks that the
hand-written matcher and loss from notebook 02 agree with HuggingFace's
internal implementation. Verified on this machine:

```
term                ours            hf       delta
loss_ce         1.889400      1.889400    0.00e+00
loss_bbox       0.491924      0.491924    0.00e+00
loss_giou       1.320578      1.320578    0.00e+00
total           6.990177      6.990177    0.00e+00
```

The `.py` files are the source of truth (they diff in git, and VS Code / Cursor
open them as notebooks). Generate `.ipynb` with:

```bash
cd car-damage-lab && .venv/bin/python scripts/py2ipynb.py
```

---

## Run it

The `.venv` is already built (torch 2.13.0 + torchvision 0.28.0, matched, MPS
available). Sanity-check it first:

```bash
cd /Users/Apple/Desktop/Projects/my-agent/car-damage-lab && .venv/bin/python scripts/smoke_test.py
```

Then:

```bash
cd /Users/Apple/Desktop/Projects/my-agent/car-damage-lab && export ROBOFLOW_API_KEY=... && .venv/bin/jupyter lab
```

`rfdetr` for notebook 03 is installed separately so a break there can't block
notebooks 01–02:

```bash
cd /Users/Apple/Desktop/Projects/my-agent/car-damage-lab && uv pip install --python .venv/bin/python rfdetr
```

On the 5080 box, install torch from the Blackwell index first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

---

## Roadmap

| # | Notebook | Status | Point of it |
|---|---|---|---|
| 01 | data | ready | Profile the dataset so you know your ceiling before training |
| 02 | DETR | ready | Build the Hungarian matcher and set-prediction loss yourself; verify against HuggingFace to 1e-5; then open the model up — cross-attention, query specialisation, feature maps, TIDE error split |
| 03 | RF-DETR | ready | Strong 2026 baseline. Same harness, same split, same resolution |
| 04 | YOLO26 | next | Anchor-free, NMS-free conv detector as the counterpoint. `scripts/coco2yolo.py` guarantees identical data. The question is not "which wins" but *where each one's error budget goes* — see the hypothesis below |
| 06 | DINOv3 | **after 04** | Promoted ahead of 05. The backbone question, and under the panel-box framing it is the *cheapest evidence on the actual bottleneck* — see below |
| 05 | SAM3 | last, scoped down | Promptable segmentation, kept as a qualitative notebook with a narrowed claim. A panel-sized box prompt returns a panel mask, not a damage mask — see below |

Rows are in **execution order**, not numeric order — 06 before 05 is deliberate.
The notebook filenames keep their numbers so existing paths and `BENCHMARK.md`
cross-references stay valid.

### The notebook-04 hypothesis, restated

The old one was "DETR should do relatively better on the long thin scratches,
YOLO on latency". Its premise does not exist: 97.3% of boxes are COCO-large and
there are 51 scratch annotations in 22,006, none of them in valid. **Withdrawn.**

**Hypothesis to test instead:** with panel-sized boxes and IoU-forgiving geometry,
localisation is not where these three separate. DETR, RF-DETR and YOLO26 will be
separated by **tail-class classification** — the nine classes under 250 train
instances — and by latency. Concretely: the between-model spread in per-class AP50
on the low-support classes should exceed the spread in the headline pooled AP50,
and the TIDE split (`BENCHMARK.md` §3, nice-to-have) should put the between-model
AP gap in the `cls` bucket rather than `loc`.

**What limits the test, stated with the hypothesis rather than after it:** only
**four** of those nine classes have any valid support to compute an AP50 on
(`Signlight-Damage` 14, `pillar-dent` 10, `paint-chip` 7, `paint-trace` 4); the other
five have zero valid boxes. So the "spread on the low-support classes" is a spread
over four cells at n ≤ 14, with intervals wide enough to decline a ranking
(`BENCHMARK.md` §3.4). The `cls`-vs-`loc` half of the prediction is the part this
split can actually resolve, because it pools every box; the per-class half is
suggestive at best.

**What would falsify it:** the oracle-corrected TIDE deltas showing the gap living
mainly in `loc`; or `AP75 − AP50` differing across models by more than the
low-support-class AP does; or the ranking on pooled single-class AP (§3.4 —
"was there damage at all", classification collapsed away) reproducing the ranking
on 22-class mAP, which would mean the class tail is not what is separating them.
Each of those is readable off artifacts these notebooks already write.

### Why DINOv3 (06) moves ahead of SAM3 (05)

The old ordering put the backbone question last. Under the measured framing it
belongs directly after 04, on three grounds:

1. **It attacks the bottleneck.** If the difficulty is fine-grained
   classification of panel/damage-type categories with 8–70 examples, strong
   self-supervised features are the standard answer — that regime is exactly what
   DINOv3-class features are good at, and the ResNet-50-vs-frozen-ViT swap inside
   nb02's own loop is the one genuinely controlled comparison in this repo
   (`BENCHMARK.md` §1): same loop, same matcher, same schedule, same harness.
2. **The k-NN probe needs no training at all.** Frozen features + k-NN over the
   train set, scored through the same harness, is CPU-cheap and gives per-class
   numbers on the tail *today*. It is cheap evidence on exactly the classes
   where a from-scratch detector head has 8 gradients to learn from — and it
   doubles as the floor probe `BENCHMARK.md` §3.10 already wants.
3. **It is falsifiable on the tail specifically — but on four classes, not nine.**
   Compare frozen-DINOv3 k-NN per-class accuracy against the trained detectors'
   per-class AP50 on the low-support classes. Say the arithmetic out loud, because
   it bounds the whole argument: of the nine sub-250-instance classes only
   `Signlight-Damage` (14), `pillar-dent` (10), `paint-chip` (7) and `paint-trace`
   (4) have *any* valid support to compare an AP50 against; the other five have
   zero valid boxes and print `—` on both sides. So this is a four-cell comparison
   at n ≤ 14, and it can only ever be suggestive. If the k-NN probe is competitive
   on those four while losing on the head classes, the bottleneck is plausibly
   representation rather than detection — which redirects the rest of the roadmap.
   It is not a result those four cells can establish on their own.

### Notebook 05 (SAM3), reframed honestly

"Detect the panel, then segment the scratch inside the box" is not something this
dataset supports. The box is the panel: the median annotation is 25.6% of the
frame, so prompting SAM3 with it returns a **panel mask** — bumper, door, bonnet
— not the damage region. There is no mask ground truth either, so nothing about
the output is scoreable (`BENCHMARK.md` §6).

What is left, stated plainly as limited:

- **Legitimate:** SAM3's text/concept prompting evaluated *as a zero-shot
  detector*, boxes out, through the same harness on the same `image_id`s. That
  produces a comparable AP50 row with no training, and it tests whether an
  open-vocabulary model can name a damaged panel at all.
- **Legitimate but narrow:** panel-boundary masks for figures and for repair-area
  arithmetic. Useful for presentation, not for a metric.
- **Not supported by this data:** any claim that SAM3 recovers damage extent,
  scratch geometry, or a mask tighter than the panel. Not attempted, not shown.

So 05 stays on the roadmap as a qualitative notebook with one scoreable row
(text-prompted detection) and stays last.

Notebook 02's closing cell lists six one-line experiments worth running before
moving on — `auxiliary_loss=True` is the biggest single convergence win.

### Terminology

"Detect boxes first, then segment inside them" is **instance segmentation**, not
semantic segmentation. Semantic segmentation labels every pixel with a class and
does not separate two dents on the same panel, so instance masks are the right
target *in general* — and the box-prompt route is the right mechanism for getting
them without pixel labels. The caveat is dataset-specific and load-bearing here:
with panel-level boxes, the instances the prompt can recover are **panels**, not
damage marks. The mechanism is sound; the annotation granularity is what limits
what it can return.
