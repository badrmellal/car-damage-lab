# car-damage-lab

DETR → RF-DETR → YOLO26 → SAM3 → DINOv3 on the Curacel car-damage dataset,
in PyTorch, locally, with one shared evaluation harness so the comparisons
actually mean something.

---

### Fatal — training would not start

| # | Bug | Where | Fix |
|---|---|---|---|
| 1 | Dataset downloaded as `"yolov8"`, but `rfdetr` reads COCO JSON. Training dies on a missing `_annotations.coco.json`. | RF-DETR cell 3 | Download `"coco"`. YOLO format is generated later from the *same* COCO source (`scripts/coco2yolo.py`) so both models see identical data. |
| 2 | `boxes = torch.as_tensor([])` on an image with no annotations → shape `[0]`, not `[0, 4]`. torchvision asserts; DETR NaNs. | Faster R-CNN dataset | `.reshape(-1, 4)` and explicit dtypes. |
| 3 | Zero-width/height boxes are never filtered → `"All bounding boxes should have positive height and width"`. | Faster R-CNN dataset | Clamp to canvas, drop anything ≤ 1px. |

### Silent — trains fine, scores badly, no error

| # | Bug | Why it's invisible |
|---|---|---|
| 4 | `labels.append(ann['category_id'])` used raw. Roboflow's COCO export has a **placeholder `category_id` 0** with zero annotations. For torchvision it collides with the reserved background class; for DETR it wastes a logit and shifts every class by one. | Loss still decreases. Just to a worse optimum. |
| 5 | `transforms(image, target)` with **plain tensors** and `torchvision.transforms.v2`. The image flips, the boxes **do not**. | No warning at all. Roughly −10 mAP. Notebook 01 §5 demonstrates it side by side. |
| 6 | `read_image(...)[:3, ...]` on a grayscale or CMYK JPEG yields 1 or 4 channels, not 3. | Crashes only on the specific images that have it. |
| 7 | `num_classes = 6` guessed in a comment. | Off-by-one in the head is not an error. |
| 8 | `cv2.imread` (BGR) fed to `model.predict` (expects RGB). | Boxes still come out. Just worse. Notebook 03 §5 shows the delta. |
| 9 | No `warmup` on the LR. torchvision's own reference recipe has one because Faster R-CNN's first iterations diverge without it. | Looks like "bad hyperparameters". |

### Missing — the part that actually matters

10. **There is no evaluation anywhere.** No mAP, no per-class AP, no PR curve.
    The plan is to compare RF-DETR against YOLO26 later, and there is nothing
    to compare with.

11. **`device` is printed and then never used.** `model.train(...)` in the
    RF-DETR cell is never told where to run.

12. **`RFDETRSmall` was imported by name from a blog post.** The class names in
    `rfdetr` have changed across releases. Notebook 03 introspects the package
    instead.

### Environment (found on this machine)

13. `torch 2.11.0` + `torchvision 0.23.0` in the homebrew Python are a
    **mismatched pair** — `torchvision::nms does not exist`. They ship
    together; upgrading one alone breaks every detection op. This lab uses its
    own `.venv` so it can't be poisoned by the global install.

14. On the RTX 5080 (Blackwell, `sm_120`) a stock `pip install torch` may have
    no kernels for that arch. `cdlab.device.check_env()` checks
    `torch.cuda.get_arch_list()` and tells you to use the cu128 index.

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

**But it cannot be made truly equal, and pretending otherwise would be the
dishonest part.** DETR resizes the short side to 640 and preserves aspect ratio;
RF-DETR square-resizes to the nearest multiple of 56 (616); YOLO letterboxes.
Those are architecturally forced, and on a 4:3 photo the pixel counts differ by
roughly 1.7×. The protocol therefore fixes the *declared* short side and
**reports the measured megapixels actually fed to each model** as a table
column, so a reader can see the gap instead of being told it doesn't exist. See
`BENCHMARK.md` §4.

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
| 04 | YOLO26 | next | Anchor-free, NMS-free conv detector as the counterpoint. `scripts/coco2yolo.py` guarantees identical data. The question is not "which wins" but *where each one's error budget goes* — DETR should do relatively better on the long thin scratches, YOLO on latency |
| 05 | SAM3 | after | Promptable segmentation. Feed the winner's boxes in as prompts → instance masks with zero mask labels. Also worth testing SAM3's concept/text prompting directly against the detectors, since it can segment "scratch" from a phrase |
| 06 | DINOv3 | after | The backbone question. Two experiments: (a) swap DETR's ResNet-50 for a frozen DINOv3 ViT and re-run notebook 02 — this is the cleanest test of "does self-supervised pretraining beat supervised here"; (b) k-NN on frozen DINOv3 features as a *label-free* damage retrieval baseline |

Notebook 02's closing cell lists six one-line experiments worth running before
moving on — `auxiliary_loss=True` is the biggest single convergence win.

### Terminology, since it decides notebook 05

What you described — "detect boxes first, then segment inside them" — is
**instance segmentation**, not semantic segmentation. Semantic segmentation
labels every pixel with a class and does not separate two dents on the same
panel. For damage assessment you almost certainly want instance masks, which is
why the box-prompt → SAM3 route is the right one: no pixel labelling required.
