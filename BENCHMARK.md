# BENCHMARK.md — the protocol

This file is the contract. Every number in `README.md` is produced by
`scripts/make_report.py` from artifacts under `runs/`, under the rules written
here. If a number cannot be traced to an artifact produced under this protocol,
it does not go in the README.

Dataset: Curacel car damage (Roboflow Universe), ~1–2k images, heavy class
imbalance, many long thin objects (scratches). Task: object detection, boxes.

Two things to say before anything else, because they set the ceiling on
everything below:

- **The split is small.** A val split of ~150–300 images gives an AP50 whose
  95% resampling interval is roughly 10 points wide. This benchmark is built to
  report that interval rather than hide it, and to refuse to rank models on
  gaps it cannot resolve.
- **This is not an architecture comparison.** It is a comparison of three
  *projects* — a hand-written DETR loop, the `rfdetr` package's own trainer, and
  `ultralytics` — sharing one dataset, one split, and one scorer. Section 4 says
  exactly which knobs that leaves unequal.

---

## 1. What is being compared, and what is held fixed

### Compared

| Row | What it is | Why it is in the table |
|---|---|---|
| `whole-image` | one box covering the image, majority class, score 1.0 | the floor — makes AP50 = 0.40 interpretable |
| `DETR-R50` | HF `transformers`, hand-written matcher/loss (nb02) | the pedagogical reference implementation |
| `RF-DETR` | `rfdetr` package, its own trainer (nb03) | strong 2026 set-prediction baseline |
| `YOLO26` | `ultralytics` (nb04) | anchor-free conv counterpoint |
| *(later)* `SAM3` | box-prompted masks | not on the detection table; see §6 |
| *(later)* `DINOv3-DETR` | backbone swap in nb02's own loop | the one genuinely controlled comparison in the repo |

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
| coordinate frame | original image pixels (`scale_boxes` before `DetectionAccumulator.add`) | `cdlab.evaluate.scale_boxes` |
| label space | contiguous ids via `cdlab.coco.build_label_maps`, `contiguous_to_cat` on the way out | `LabelMaps` |
| reference device for every reportable number | one machine (the RTX 5080 / CUDA box) | `runs/env.json` from `cdlab.device.check_env()` |
| seed | `cdlab.device.seed_everything(seed)`, seed recorded per run | `runs/<model>/train_config.json` |
| checkpoint-selection criterion | **val AP50** via `evaluate()` on the full valid split, for every model | see §4, this is currently violated |
| threshold-selection procedure | selected on `valid`, applied frozen to `test` | §3.6 |
| pycocotools version | pinned exactly in `uv.lock` | `runs/env.json` |

**Not fixed, and cannot be** — input geometry, trainer, augmentation, epoch
count, and per-model tuning effort. Each is disclosed in §4 and carries a
column or a footnote. `runs/waivers.json` holds one human-written reason string
per waived field; the generator prints those verbatim as README footnotes
rather than silently asserting them away.

### Val / test discipline

`cdlab.coco.find_splits` already returns `test` and nothing currently reads it.
Under this protocol: **every** decision — checkpoint selection, resolution,
hyperparameters, thresholds, which plots to show — happens on `valid`. `test` is
scored once per model, at the end, and is the headline column. `runs/test_evals.jsonl`
logs each test evaluation; it is a **self-discipline log, not evidence** (I
control the file), and the README says so.

I do **not** publish the val-minus-test gap as a "selection overfitting" metric.
At this n it is dominated by plain split-to-split sampling noise and is not
separable from it. Both columns are shown; the difference is left uninterpreted.

---

## 2. Headline results table — column by column

Eight columns. Generated between `<!-- BENCH:START -->` / `<!-- BENCH:END -->`
markers, stamped with the git SHA, the `runs/config.json` hash, and the run
timestamp.

| # | Column | Exact source |
|---|---|---|
| 1 | **Model** | `metrics_test.json["name"]` + package name/version from `runs/env.json` |
| 2 | **Params (M)** | `bench.json["params"]["total_m"]` ← `cdlab.evaluate.count_params`. *nb03 currently omits this; `viz.plot_latency_vs_accuracy` silently falls back to 20M and prints `?M`. Must be backfilled.* |
| 3 | **Input MPx** | measured median input tensor `H×W` actually fed to the network, from the behavioural fingerprint (§3.8), not a declared config string. This column exists because it is not equal across models — see §4. |
| 4 | **AP50 test [95% CI]** | `metrics_test.json["metrics"]["AP50"]`, interval from `runs/uncertainty.json` (§3.2) |
| 5 | **AP test** | `metrics_test.json["metrics"]["AP"]` (COCO AP@[.5:.95]) |
| 6 | **AP50 valid** | `metrics_valid.json["metrics"]["AP50"]` — the selection split, labelled as such |
| 7 | **Forward ms (p50 / p95)** | `bench.json["latency"]["forward"]`, iso-geometry row at 616×616, batch 1, CUDA, from `cdlab.evaluate.benchmark_latency` |
| 8 | **End-to-end ms (p50)** | `bench.json["latency"]["e2e"]` — PIL in, boxes in original frame out, same device, same n |

Rules the generator enforces on this table:

- **Any AP cell whose CI overlaps another model's CI is not bolded.** No winner
  is declared on a gap the split cannot resolve. The caption states the minimum
  resolvable AP50 difference.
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
~200 images landed in the split. Turns "RF-DETR beats DETR by 3.1 AP50" into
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

#### 3.3 Thinness- and size-stratified AP — the dataset-specific axis

**Shows:** AP restricted to the object regime that defines this dataset. COCO's
`APs/APm/APl` cut on absolute area at 32²/96², so a 400×8px scratch (area 3200)
is "medium" — the same bucket as a 56×56 dent. The metric the repo currently
reports is blind to the dataset's defining difficulty.

**How:** buckets chosen from the real distribution, which
`cdlab.coco.dataset_stats` already returns (`widths`, `heights`, `aspects`,
`rel_areas`): min-side `<8 / 8–16 / 16–32 / >32` px, and `|log2(w/h)| < 1` vs
`≥ 1.5`. Copy the val COCO json, mark every out-of-bucket annotation, write a
tempfile, re-run `cdlab.evaluate.evaluate()` on the already-saved
`predictions.json`.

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

If the thin bucket turns out to be >80% scratch annotations, it is dropped and
the README points at per-class AP instead — a renamed class is not an analysis.

#### 3.4 Per-class AP with support counts, and pooled single-class AP

**Shows:** what the headline is made of. COCO mAP is an unweighted mean over
classes, so a class with 6 val instances weighs the same as one with 800.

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

#### 3.5 The repaired matcher — a prerequisite, not an analysis

`cdlab.evaluate.classify_errors` is wrong in three ways, all confirmed by
reading `evaluate.py:230-245`:

1. **No score sorting.** Matching walks predictions in array order, so a
   low-confidence sloppy box can consume the best GT before a high-confidence
   tight one.
2. **Duplicates count as TPs.** One GT and two overlapping predictions returns
   `{"tp": 2}` — TP exceeds `n_gt`, and a model that fires three boxes per
   scratch scores *better*. This is exactly the NMS-free-vs-NMS question the
   repo cares about.
3. **Wrong-class detections consume the GT** (`matched_gt.add(j)` in the `cls`
   branch), suppressing the corresponding `miss`. A model that labels every
   scratch a dent reports zero misses. Relatedly, `loc` is assigned on IoU alone
   with no class check, so wrong-class-*and*-sloppy is filed as a localisation
   error.

Rewrite once, share with §3.6 and §3.7: sort predictions by score descending,
greedy one-to-one match at IoU ≥ 0.5 **with class checked before the loc
branch**, consume GT, add an explicit `dupe` bucket for a second match onto an
already-consumed GT, and count cls-consumed GT as misses. Unit-tested in
`scripts/smoke_test.py` against hand-built cases including the one-GT /
two-overlapping-predictions case that currently returns `tp=2`.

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
"auto-approve above Y". Publicly recommending an auto-approval threshold for
someone else's insurance pipeline off ~150 val images and an invented cost ratio
is not something this repo does.

**cdlab:** `cdlab.evaluate.box_iou_np`, `cdlab.viz.plot_score_distribution`,
`cdlab.evaluate.EvalResult.pr_curve` (for the PR *shape* only),
`cdlab.viz.plot_pr_curves`.

#### 3.7 Latency with stage-level parity

**Shows:** deployment cost, split so an architectural claim is separable from an
implementation artifact.

The current numbers cannot go in the same table and this is the first thing a
reviewer will catch. `notebooks/02_detr_pytorch.py:744` times
`model(pixel_values=..., pixel_mask=...)` — tensors already device-resident, no
preprocess, no decode, no threshold. `notebooks/03_rfdetr.py:292` times
`model.predict(pil, threshold=0.5)` — PIL decode, resize, normalise, H2D copy,
forward *and* decode, at a threshold that differs from the 0.001 used for
evaluation. Warmup also differs (10 vs 5), and DETR's `sample = (pv[:1], pm[:1])`
is whatever the last val batch's padded canvas happened to be — a random,
undocumented input shape.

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
- Two rows per model: **iso-geometry** (every model at 616×616) and **native**.
  Column 3 of the headline table carries the measured pixel count so a 40% input
  difference is never read as architecture.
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
what fills column 3 of the headline table, and it is a check a string comparison
cannot make.

`scripts/make_report.py`:
- hard-fails on disagreement in GT sha256, split, `MIN_SCORE`, `MAX_DETS`;
- fails on a *geometry* disagreement **unless** a `runs/waivers.json` entry with
  a human-written reason exists, which it prints verbatim as a footnote. Without
  the waiver path the assert would fire on day one (the DETR/RF-DETR resize
  difference is architecturally forced) and would get commented out — worse than
  not having it;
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

**Shows:** whether AP50 = 0.42 means the models are weak or the labels are.
Both are afternoon-scale and their absence damages credibility more than any
missing model.

- **Floor:** the `whole-image` baseline row (§1), plus optionally a frozen-backbone
  kNN probe (needed anyway for nb06). Both scored through the identical harness.
- **Ceiling:** re-annotate ~50 val images myself, blind, and compute box-level
  agreement against the shipped labels (IoU ≥ 0.5 matching, class agreement
  rate). That is the label-noise ceiling no model can cross. Published next to
  the results table as k/n with a Wilson interval, and explicitly marked as
  non-blind-to-the-project and by a non-expert annotator.

The ceiling is also what makes §3.11's `cls` bucket readable: classification
errors against genuinely ambiguous scratch-vs-dent labels are not model errors.

---

### NICE TO HAVE — real content, but the repo is credible without them

| Analysis | What it shows | How / cdlab | Guardrail |
|---|---|---|---|
| **TIDE AP-delta decomposition** | where the missing AP goes (cls / loc / dupe / bkg / miss), as *AP recovered by an oracle fix*, which is what ranks what is worth fixing | build an oracle-corrected copy of `predictions.json` per error type, re-run `cdlab.evaluate.evaluate`; matcher from §3.5 | oracle deltas are **independent, never stacked**, never summed to 100%; validated against `tidecv` on one run; compared at a matched operating point (same detections/image or same recall), not at each model's own F1 argmax; buckets bootstrapped |
| **Calibration** | whether a score of 0.7 means 70% precision; whether a shared numeric threshold is even the same operating point across models | new `calibration()` on the §3.5 matcher; equal-**mass** bins with n printed; `cdlab.viz` reliability plot next to `plot_pr_curves` | reported before *and after* temperature scaling on held-out data (post-hoc-calibrated ECE is the deployment-relevant number and far closer to an architecture property); labelled "precision vs confidence (IoU≥0.5, greedy matching, maxDets=100)", not "probability calibration"; bootstrapped bands, and if they swallow the diagonal, say the split is too small |
| **Export viability + post-export ΔAP50** | ONNX/CoreML/TensorRT pass-fail, and whether the exported graph still scores the same. The **strongest axis available**: a paired within-model delta on identical image_ids through the same `DetectionAccumulator` — pretraining, augmentation, tuning, budget and seed all cancel | export, run under onnxruntime, feed detections into `DetectionAccumulator` → `evaluate()` | parity reference must be **PyTorch CPU fp32** on the same fixed images, never MPS/CUDA, or the delta is a device measurement; toolchain versions pinned and printed; failures quoted verbatim (a quoted opset error cannot be a confounded comparison). `onnx`/`onnxruntime`/`coremltools` are **not installed** — this starts as an install-and-debug phase |
| **fp16 / INT8 PTQ** | ΔAP50 and Δlatency under quantisation | fixed 200-image calibration set from **train**, same images for every model, percentile histogram calibrator | lead with **pooled** ΔAP50 (a paired within-model delta, defensible); per-class delta published only where the CI excludes zero, always with that class's box count in the cell; state what fraction of each pipeline was actually quantised, since DETR's postprocess is Python and never quantised; fp16 on CUDA only |
| **Seed variance** | run-to-run noise from init and data order, which on 1–2k images is the same order as the between-model gaps | parameterise seed, `runs/<model>/seed<k>/`, aggregate | first prove reproducibility: two runs at seed 0 must land within a stated tolerance. `cdlab.device.seed_everything` sets no DataLoader generator, no `worker_init_fn`, no determinism flags, so today this would measure seed variance *plus* untracked nondeterminism. Report min/max/range, not mean±sd, until n≥5. **Do not transfer a noise floor between models** — it is a property of the loss surface and the augmentation RNG, not the dataset. If only one model is affordable, run 5 seeds on it and say it is not known to bound the others. For `rfdetr`/`ultralytics`, verify the package actually exposes a seed and record which RNG it controls, or write "seed not controllable through the package API" |
| **Data saturation curve** | "should I pay to label 2000 more images" — more valuable to a deployer than a 1.4-point gap | nested class-stratified subsets over duplicate **clusters** (§3.1), `runs/<model>/frac<f>/` | **one model, ≥3 seeds, titled as a dataset property** — not a cross-model comparison. At 10% of ~1.2k train images DETR will sit near AP 0 under any sane budget, and that is a convergence measurement plotted as data efficiency. Train to early-stop on val AP50 and report achieved epochs/steps per point. Rare classes marked "undefined below 25%". If seeds are unaffordable, do not publish it |
| **Cost to reproduce** | wall-clock and GPU-hours to reach an absolute AP50 target fixed once in `runs/config.json` | periodic eval hook → `runs/<model>/history.jsonl` `{step, epoch, wall_clock_s, val_AP50, peak_mem_gb, lr}` | titled "cost to reproduce each result with that project's own recommended recipe". It ranks **projects, not designs** (§4). Target never defined as "% of best across models" — that moves when a model is added. Eval time excluded from the clock and logged separately, identical cadence in steps. If per-epoch AP is unobtainable through `rfdetr`'s API, show DETR's curve alone titled "is DETR converged at the cutoff?" — a dense curve against three dots is worse than no chart |
| **Corruption robustness** | AP50 retention under JPEG q∈{75,50,30,15}, motion blur, low light + Poisson noise, and specular glare on glossy paint | corrupt at original resolution *before* `cdlab.dataset.eval_transforms`, write once to `data/corrupt/`, reuse `evaluate()` verbatim (photometric corruptions leave GT unchanged) | see §4 — irreducible. Titled "robustness of each model as trained by its own package, default augmentation included", with each model's train-time augmentation list printed in its row. Absolute corrupt AP50 published alongside retention, never retention alone. Perspective/off-angle dropped from the headline matrix (warping does not produce the correct axis-aligned box, and it hits thin scratches hardest) |
| **Cold start** | fresh-process time to first detection | `scripts/cold_start.py` per model in a subprocess, `runs/<model>/coldstart.json` | publish a shared "import torch only" row and express each model as a delta over it, since the common constant dominates. `HF_HUB_OFFLINE=1` with a warm cache or you are timing wifi. Titled "Python process cold start, dev hardware", kept out of any table containing accuracy |
| **Failure gallery** | four deterministic panels: most-missed, most-hallucinated, largest cross-model disagreement, suspected label errors | move nb02/nb03's existing ranking into `scripts/make_report.py` off `predictions.json`; `cdlab.viz.compare_gt_pred`, `cdlab.viz.draw_boxes` | panels selected at each model's own §3.6 operating point or at matched recall — **never at a shared 0.5**, which ranks calibration, not disagreement. Secondary sort on `image_id` (ties currently resolve by loader order). The label-error panel is retitled "suspected label errors surfaced by model X" and makes no ceiling claim — the ceiling comes from §3.10's model-independent re-annotation. Same dataset-licence check as §3.1 |
| **AP vs IoU threshold** | localisation tolerance | needs `_precision` persisted — `save_result` currently drops it; add `np.savez_compressed(runs/<m>/precision.npz, ...)` while editing `evaluate.py` | only for classes above ~50 val instances, with n printed. Converted to a dataset-specific x-axis ("for the median scratch, IoU 0.75 requires every box edge within ~1.8px") — the raw monotone-decreasing curve is the generic COCO plot and shows nothing. Shade the §3.10 annotator-jitter band on it: above the band the model is the limit, inside it the labels are |

---

## 4. Confounds and limitations

Written in the first person because these are my choices and my exposure.

**The models do not see the same pixels, and I cannot make them.**
`cdlab.dataset.eval_transforms` resizes DETR's short side to 640 with
`max_size=1024`, aspect-preserving, then `collate_padded` pads to the batch max —
up to ~655k px. `notebooks/03_rfdetr.py:123` computes
`RESOLUTION = round(640/56)*56 = 616` **square** — ~379k px, and it distorts
aspect ratio. YOLO will letterbox to a 32-multiple square, a third geometry. That
is up to a 1.7× pixel-count gap before a single kernel launches, and it is forced
by RF-DETR's patch/window constraint, not a bug I can reconcile. So the README's
current claim that "input resolution is a protocol decision, fixed once in
`runs/config.json`" is **false today and I have removed it.** Every AP delta in
this benchmark is a checkpoint-plus-geometry delta, not an architecture delta.
Column 3 of the headline table carries the measured pixel count so nobody has to
take my word for it, and §3.7 adds one iso-geometry latency row at 616×616 where
at least the timing is matched. The thin-object stratum (§3.3) is where this
bites hardest — a horizontal scratch is squashed ~25% thinner in RF-DETR's input
than in DETR's — so the "models collapse below 16px min-side" sentence is partly
reporting a square resize.

**I am comparing training recipes, not architectures.** `nb02` is a hand-written
loop: AdamW, OneCycle, clip 0.1, no EMA, no `channels_last`, no `torch.compile`,
and `cdlab.dataset.train_transforms` deliberately excludes mosaic.
`notebooks/03_rfdetr.py:171` calls `model.train(...)` and hands `rfdetr`'s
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
`notebooks/02_detr_pytorch.py:505` saves `best.pt` on lowest val loss — computed
on `val_loss(model, val_loader, max_batches=25)`, i.e. the first 25 batches in
loader order, a partial and order-dependent slice — while `rfdetr`'s trainer
selects its best checkpoint on val mAP. Selecting directly on the reported metric
is a free advantage of unknown size, worth plausibly several AP points, and it
survives every other fix. DETR's val loss and val AP50 also decouple: the loss
keeps falling while AP plateaus. Both are fixed before any number ships — full
valid split, selection on val AP50 via `evaluate()` for every model — which is
also why the headline column has to be `test`.

**Training budget is currently a function of which laptop ran the notebook.**
`notebooks/02_detr_pytorch.py:409-411` sets `EPOCHS = 12 if mps else 50`;
`notebooks/03_rfdetr.py:126` hardcodes 30; effective batch is 16 via grad-accum
in nb03 and `cfg["batch_size"]` in nb02. A DETR row produced at 12 epochs is a
**lower bound on DETR, not a DETR result**. One reference device (the 5080), one
budget policy stated in `runs/config.json`, matched effective batch, and MPS rows
marked non-reportable.

**My confidence intervals are a lower bound on my uncertainty.** The §3.2
bootstrap resamples images with the trained weights held fixed. It does not
include seed variance, which on a dataset this size is plausibly the *larger*
term. Unless the seed study lands, the honest sentence is "training-seed variance
is not measured; each row is one training run", and I write exactly that rather
than letting a tight-looking interval imply otherwise.

**The bootstrap assumes val images are independent, and Roboflow exports often
break that.** Near-duplicates *inside* val make the interval too narrow — the one
direction that makes the method actively harmful, because I would then declare a
difference significant using a technique sold as conservative. That is why §3.1
runs first and why the resample unit becomes the duplicate cluster if leakage is
material.

**The test split is small, probably smaller than valid.** Its interval is wider
than the val one. It is the headline because it is the only unselected split I
have, but it is a sanity check on the val number, not a tiebreaker, and it cannot
resolve the 3–4 point gaps a README wants to claim. The stated minimum resolvable
difference goes in the caption.

**The stratified and per-class numbers are noisier than the headline they slice.**
Cutting ~460 val boxes into thinness buckets leaves buckets of tens. Every such
cell carries its support count and its CI, and cells under 25 instances are
greyed with no winner bolded. Publishing a stratum table without intervals is
publishing noise at higher resolution.

**Robustness measures package augmentation, not architecture.** `ultralytics`
trains on mosaic, HSV jitter, blur and RandomPerspective by default;
`cdlab.dataset.train_transforms` gives DETR photometric distort, zoom-out, IoU
crop and hflip and *deliberately* no mosaic; `rfdetr`'s augmentation is whatever
its trainer ships and this repo neither sets nor inspects it. So YOLO will win the
perspective and much of the photometric row because it trained on those exact
transforms, and equalising would mean abandoning the "package as shipped"
premise the rest of the benchmark rests on. I keep the analysis and print each
model's train-time augmentation list beside its retention number, which turns the
confound into the finding. The glare-destroys-scratches result, if it holds
across all three, survives all of this and is the part worth chasing.

**Everything in this file is prospective.** `runs/` and `data/` are empty, this
is not yet a git repo, and `rfdetr`, `ultralytics`, `onnx`, `onnxruntime` and
`coremltools` are not installed. No number in this protocol has touched the real
dataset. Any magnitude quoted before the first real run is from a synthetic
stand-in and is labelled as such.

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
| **FLOPs / GMACs** | There is no protocol resolution to count at — `eval_transforms` gives every image a different `H,W` and `collate_padded` pads to the batch max, so DETR's GMAC number is whatever canvas I type in, swinging ~40% between 640×640 and 640×1024 while reading as a fixed model property. It is also a poor latency proxy for exactly these architectures (deformable/multi-scale attention is gather-bound; NMS-free decode costs real ms and zero FLOPs), `FlopCounterMode` cannot see `rfdetr`/`ultralytics` numpy postprocess at all, and it is device-invariant so it validates nothing about an MPS-vs-CUDA gap. Params-only. |
| **Peak memory on MPS** | `torch.mps.driver_allocated_memory()` is a monotone process-wide caching-allocator high-water mark. It never comes down, so polling it measures cumulative allocator growth contaminated by everything already executed, not a per-forward peak. CUDA-only, via `reset_max_memory_allocated` in a fresh subprocess, and only as nice-to-have. |
| **fp32/fp16 artifact size** | params × 4 and × 2 — a restatement of `count_params`. Only exported/INT8 artifact sizes carry information. |
| **"Instance-weighted mAP"** | Non-standard, and a support-weighted mean of per-class AP does not recover the pooled/micro AP a reader will assume it means. Replaced by pooled single-class AP (§3.4). |
| **Throughput at the saturating batch** | On MPS unified memory there is no clean OOM — it degrades into swap. And the saturating batch on a 36–128 GB M3 Max answers no question anyone deploying this has. Fixed batches {1, 4, 8} instead. |
| **p99 latency** | Not estimable at n=200 (2nd-largest order statistic). Returns at n ≥ 1000. |
| **Jetson / iPhone absolutes** | Nothing here runs on either. M3 Max and 5080 numbers do not transfer in rank order to an 8 GB Orin or an A-series NPU, and I will not imply they do. The latency section is titled "relative ranking on dev hardware". |
| **A "safe for commercial use" verdict** | That is legal advice with a disclaimer bolted on. Whether AGPL-3.0 reaches trained weights is a contested position, not a fact readable from a LICENSE file. Facts and links only (§3.9). |
| **A recommended deployment threshold** | A public repo does not tell an insurer to auto-approve claims above τ, derived from ~150 val images and an invented cost ratio. The *method* is published; the recommendation is not. |
| **Val-minus-test gap as a selection-overfit metric** | Not identifiable at this n — the split-sampling term dominates and a 4-point gap is indistinguishable from zero. Both columns shown, the difference left uninterpreted. |
| **Cross-model data-efficiency curves** | At 10% of the train split DETR sits near AP 0 under any budget, so the left half measures convergence and gets plotted as data efficiency; scaling by steps instead of epochs just swaps that for a different overfitting regime. There is no neutral setting. Kept as a single-model saturation question (§3, nice-to-have). |
| **Segmentation-quality metrics for SAM3** | Box-prompted masks are a different task with no mask ground truth in this dataset. SAM3 gets its own qualitative notebook; it does not appear on the detection table. |
| **A single "winner"** | With intervals this wide the table's job is to show which differences the data can resolve. Where CIs overlap, no row is bolded. |
