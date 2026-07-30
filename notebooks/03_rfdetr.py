# %% [markdown]
# # 03 - RF-DETR: the production DETR
#
# Notebook 02 was about understanding. This one is about a strong number.
#
# RF-DETR keeps DETR's set-prediction formulation (no anchors, no NMS) and
# replaces the parts that made the original slow to train: a **DINOv2 backbone**
# instead of a supervised ResNet, deformable/multi-scale attention, and a
# LW-DETR-style decoder. Practically: the same interface, an order of magnitude
# fewer epochs to converge.
#
# The `rfdetr` package hides the training loop. That is fine *here* - you just
# built one by hand and know what is inside. What it does not hide is the
# evaluation, and we deliberately ignore its built-in metrics and run our own
# harness from notebook 02 so the two numbers are comparable.

# %%
import sys, json, os, inspect
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from cdlab import coco as C, dataset as D, viz as V, evaluate as E
from cdlab.device import check_env, seed_everything

seed_everything(0)
env = check_env()
print(env)
DEVICE = env.device

cfg = json.loads((ROOT / "runs" / "config.json").read_text())
CLASS_NAMES, NUM_CLASSES = cfg["class_names"], cfg["num_classes"]
DATASET_DIR = Path(cfg["dataset_dir"])
maps = C.LabelMaps(
    names=CLASS_NAMES,
    cat_to_contiguous={int(k): v for k, v in cfg["cat_to_contiguous"].items()},
    contiguous_to_cat={int(k): v for k, v in cfg["contiguous_to_cat"].items()},
    dropped=[],
)

# %% [markdown]
# ## 1. The dataset format requirement
#
# **`rfdetr` reads COCO JSON, not YOLO.** It wants exactly this layout, with the
# annotation file named `_annotations.coco.json` in each split directory:
#
# ```
# <dataset_dir>/
#   train/  *.jpg  _annotations.coco.json
#   valid/  *.jpg  _annotations.coco.json
#   test/   *.jpg  _annotations.coco.json
# ```
#
# Downloading the Roboflow export as `"yolov8"` gives you `labels/*.txt` and a
# `data.yaml` instead, and training dies on a missing
# `_annotations.coco.json`. Notebook 01 already downloaded COCO, so we are fine
# - verify it rather than assume.

# %%
required = ["train", "valid"]
for split in required + ["test"]:
    d = DATASET_DIR / split
    ann = d / "_annotations.coco.json"
    n_img = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))) if d.is_dir() else 0
    status = "ok" if ann.exists() else ("MISSING _annotations.coco.json" if d.is_dir() else "absent")
    print(f"{split:<6} {n_img:>5} images  {status}")

for split in required:
    assert (DATASET_DIR / split / "_annotations.coco.json").exists(), \
        f"{split}/_annotations.coco.json missing -- re-download with .download('coco')"

# %% [markdown]
# ## 2. Introspect the package instead of trusting a blog post
#
# `rfdetr`'s class names and `train()` signature have changed across releases.
# Print what your installed version actually offers - this cell is why this
# notebook won't rot.

# %%
import rfdetr

print("rfdetr", getattr(rfdetr, "__version__", "?"))
model_classes = sorted(n for n in dir(rfdetr) if n.startswith("RFDETR"))
print("available model classes:", model_classes)

# Prefer a small variant for local iteration; fall back through the sizes that exist.
for candidate in ("RFDETRSmall", "RFDETRNano", "RFDETRMedium", "RFDETRBase"):
    if candidate in model_classes:
        ModelCls = getattr(rfdetr, candidate)
        print("using", candidate)
        break
else:
    raise RuntimeError(f"no known RF-DETR class in {model_classes}")

print("\ntrain() signature:")
for name, p in inspect.signature(ModelCls.train).parameters.items():
    if name != "self":
        print(f"  {name:<22} default={p.default!r}")

# %% [markdown]
# ## 3. Fair-comparison settings
#
# Three things must match notebook 02 or the comparison is about preprocessing,
# not architecture:
#
# * **input resolution.** RF-DETR resizes to a square and its resolution must be
#   a multiple of 56 (patch/window constraint). We pick the multiple of 56
#   closest to notebook 02's `short_side`, and record it.
# * **the same train/valid split.** Same directories, same images.
# * **the same evaluation code.** Ours, not the package's.
#
# RF-DETR square-resizes while DETR resizes the short side and preserves aspect
# ratio, and an earlier version of this cell called that difference "real and
# unavoidable". On THIS export it is neither. The dataset is uniformly 640x640 --
# exactly one distinct (width, height) in all three splits -- so DETR's
# aspect-preserving resize has no aspect to change: 640->616 is one isotropic
# 0.9625 factor on both axes. Square in, square out, for both models. With
# `short_side = 616 = 11 x 56` the two are fed byte-shape-identical 616x616
# tensors and the pixel-count gap is exactly zero, so input geometry is a
# CONTROLLED variable here, not a confound to disclose. (The general claim
# survives for a variable-resolution export -- it just is not a claim about this
# dataset.) See BENCHMARK.md section 4.

# %%
RESOLUTION = int(round(cfg["short_side"] / 56)) * 56
BATCH_SIZE = 4 if DEVICE.type != "cuda" else 8
GRAD_ACCUM = max(1, 16 // BATCH_SIZE)      # keep the effective batch at 16
EPOCHS = 30
OUT_DIR = ROOT / "runs" / "rfdetr"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"resolution={RESOLUTION} (nearest multiple of 56 to {cfg['short_side']})")
print(f"batch={BATCH_SIZE} x grad_accum={GRAD_ACCUM} = effective {BATCH_SIZE*GRAD_ACCUM}")

if DEVICE.type == "mps":
    print("\n!! RF-DETR's trainer is written for CUDA (AMP, distributed, fused ops).")
    print("   On MPS expect it to be slow or to fall back to CPU for parts of the graph.")
    print("   Do the training on the 5080 box; this notebook still runs for inference/eval on the Mac.")

# %%
model = ModelCls()          # pretrained COCO weights download on first use
print(E.count_params(model.model.model if hasattr(model, "model") else model))

# %% [markdown]
# ## 4. Train
#
# `rfdetr` exposes callbacks, so we can still get a live curve instead of
# staring at a log. The exact callback names vary by version - the try/except
# keeps this cell working either way.

# %%
history = []

def on_epoch_end(payload):
    history.append(dict(payload))
    ep = [h.get("epoch", i) for i, h in enumerate(history)]
    keys = [k for k in ("train_loss", "test_loss", "loss", "val_loss") if k in history[-1]]
    from IPython.display import clear_output
    clear_output(wait=True)
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, k in enumerate(keys):
        ax.plot(ep, [h.get(k) for h in history], label=k, color=V.class_color(i), marker="o", ms=3)
    ax.set_xlabel("epoch"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    ax.set_title("RF-DETR training"); plt.tight_layout(); plt.show()

try:
    model.callbacks["on_fit_epoch_end"].append(on_epoch_end)
    print("live callback registered")
except Exception as exc:
    print("no callback hook in this version, training will just log:", exc)

# %%
model.train(
    dataset_dir=str(DATASET_DIR),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    grad_accum_steps=GRAD_ACCUM,
    lr=1e-4,
    resolution=RESOLUTION,
    output_dir=str(OUT_DIR),
)

# %% [markdown]
# ## 5. Inference - and the colour-channel bug
#
# `cv2.imread` returns **BGR**. `model.predict` expects **RGB** (it is a PIL /
# RGB-array API). Passing the cv2 array straight through swaps the red and blue
# channels: the model still returns boxes, they're just quietly worse, and
# nothing warns you. Rust looks like sky.
#
# Use PIL, or `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`. Prove it costs you
# something:

# %%
val_coco = C.load_coco(cfg["splits"]["valid"]["annotations"])
val_img_dir = Path(cfg["splits"]["valid"]["images"])
sample_info = val_coco.images[val_coco.image_ids[0]]
pil = Image.open(val_img_dir / sample_info["file_name"]).convert("RGB")

rgb = np.array(pil)
bgr = rgb[:, :, ::-1].copy()          # what cv2.imread would have given you

det_rgb = model.predict(pil, threshold=0.3)
det_bgr = model.predict(Image.fromarray(bgr), threshold=0.3)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
V.draw_boxes(axes[0], rgb, det_rgb.xyxy, det_rgb.class_id, det_rgb.confidence,
             class_names=CLASS_NAMES, title=f"RGB (correct) - {len(det_rgb)} detections")
V.draw_boxes(axes[1], rgb, det_bgr.xyxy, det_bgr.class_id, det_bgr.confidence,
             class_names=CLASS_NAMES, title=f"BGR fed as RGB - {len(det_bgr)} detections")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Which label space does `predict` return?
#
# `sv.Detections.class_id` comes back in the model's own label space, which for
# a COCO-JSON-trained RF-DETR is the **raw `category_id`**, not our contiguous
# ids. Check it before you score anything - an off-by-one here silently zeroes
# your mAP.

# %%
print("class_id values returned:", sorted(set(det_rgb.class_id.tolist())))
print("our contiguous ids     :", list(range(NUM_CLASSES)), "->", CLASS_NAMES)
print("coco category_ids      :", sorted(maps.contiguous_to_cat.values()))

# Decide the mapping from the evidence above, don't guess.
RETURNS_CATEGORY_IDS = min(det_rgb.class_id.tolist(), default=0) >= min(maps.contiguous_to_cat.values())
cat_to_contig = maps.cat_to_contiguous
def to_contiguous(class_ids):
    if RETURNS_CATEGORY_IDS:
        return np.array([cat_to_contig.get(int(c), -1) for c in class_ids])
    return np.asarray(class_ids, dtype=int)

print("interpreting class_id as", "coco category_id" if RETURNS_CATEGORY_IDS else "contiguous id")

# %% [markdown]
# ## 6. Evaluate through the same harness as DETR
#
# Threshold **0.001**, not 0.5. Same reason as notebook 02.

# %%
acc = E.DetectionAccumulator(maps.contiguous_to_cat)

for img_id in val_coco.image_ids:
    info = val_coco.images[img_id]
    im = Image.open(val_img_dir / info["file_name"]).convert("RGB")
    det = model.predict(im, threshold=E.MIN_SCORE)
    if len(det) == 0:
        continue
    labels = to_contiguous(det.class_id)
    keep = labels >= 0
    acc.add(img_id, det.xyxy[keep], det.confidence[keep], labels[keep])

rfdetr_res = E.evaluate("RF-DETR", acc, cfg["splits"]["valid"]["annotations"],
                        CLASS_NAMES, maps.contiguous_to_cat)
E.save_result(rfdetr_res, OUT_DIR / "metrics.json")
acc.save(OUT_DIR / "predictions.json")

# %% [markdown]
# ## 7. Head to head with notebook 02

# %%
def load_result(path):
    d = json.loads(Path(path).read_text())
    return d

detr_metrics = load_result(ROOT / "runs" / "detr" / "metrics.json")

# The COCO triple is plotted because a reader expects it, and immediately marked
# as unquotable, because on this GT it is not a size measurement. Support comes
# from the size buckets notebook 01 froze into config.json, so the annotation is
# read off the data rather than typed in.
BUCKET_N = cfg.get("stats", {}).get("valid", {})
UNESTIMABLE = {k: BUCKET_N.get(b) for k, b in (("APs", "small"), ("APm", "medium"))}

fig, ax = plt.subplots(figsize=(8.6, 3.9))
metrics = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
x = np.arange(len(metrics))
for i, (name, m) in enumerate([("DETR-R50", detr_metrics["metrics"]),
                               ("RF-DETR", rfdetr_res.metrics)]):
    bars = ax.bar(x + (i - 0.5) * 0.38, [m[k] for k in metrics], 0.38,
                  label=name, color=V.class_color(i))
    ax.bar_label(bars, fmt="%.3f", fontsize=6)
for j, k in enumerate(metrics):
    n = UNESTIMABLE.get(k)
    if n is None:
        continue
    ax.axvspan(j - 0.5, j + 0.5, color="#C44E52", alpha=0.10, zorder=0)
    ax.text(j, ax.get_ylim()[1], f"n={n} GT\nNOT ESTIMABLE", fontsize=6.5,
            color="#C44E52", ha="center", va="top")
ax.set_xticks(x); ax.set_xticklabels(metrics); ax.legend(); ax.grid(axis="y", alpha=0.25)
ax.set_title("identical val split, identical eval code  --  shaded columns are unquotable here")
plt.tight_layout(); plt.show()

print(f"val size buckets: {BUCKET_N} -> APs/APm rest on {UNESTIMABLE['APs']} and "
      f"{UNESTIMABLE['APm']} boxes; APl is the AP again. Do not rank the models on the shaded "
      "columns, and do not average over them -- use 01b's percentile strata instead.")

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(NUM_CLASSES)
ax.bar(x - 0.2, detr_metrics["per_class_ap50"], 0.4, label="DETR-R50", color=V.class_color(0))
ax.bar(x + 0.2, rfdetr_res.per_class_ap50, 0.4, label="RF-DETR", color=V.class_color(1))
# Support goes in the tick label, not a caption. A per-class bar pair without it
# invites ranking two models on a class with 8 training boxes -- which is the
# single easiest way to read noise as an architecture difference on this dataset.
_val_n = cfg.get("stats", {}).get("valid_per_class", {})
_train_n = cfg.get("stats", {}).get("train_per_class", {})
ax.set_xticks(x)
ax.set_xticklabels([f"{c}\ntrain {_train_n.get(c, '?')} / val {_val_n.get(c, '?')}"
                    for c in CLASS_NAMES], rotation=45, ha="right", fontsize=6.5)
ax.set_ylabel("AP50"); ax.legend()
ax.set_title("per-class AP50, with the support each cell is estimated from")
plt.tight_layout(); plt.show()

_thin = [c for c in CLASS_NAMES if _val_n.get(c, 0) < 25]
if _thin:
    print(f"{len(_thin)}/{NUM_CLASSES} classes have under 25 val instances "
          f"({', '.join(_thin)}). cdlab.report flags these UNDERPOWERED and notebook 01b measured "
          "the interval: at n=25 the 95% CI on that class's AP50 is roughly +/-0.15-0.25, so a gap "
          "between the two bars there is not a result. Macro AP averages them in at equal weight.")

# %% [markdown]
# ## 8. Latency, same protocol

# %%
lat = E.benchmark_latency(lambda s: model.predict(s, threshold=0.5), pil, DEVICE, n=30, warmup=5)
print(lat)

(OUT_DIR / "bench.json").write_text(json.dumps({
    "name": "RF-DETR", "latency": lat,
    "AP50": rfdetr_res.metrics["AP50"], "AP": rfdetr_res.metrics["AP"],
    "resolution": RESOLUTION, "device": DEVICE.type}, indent=2))

# %% [markdown]
# ## 9. Where they disagree
#
# The interesting images are the ones where one model finds the damage and the
# other doesn't. That's where you learn something the mAP table can't tell you.

# %%
detr_preds = json.loads((ROOT / "runs" / "detr" / "predictions.json").read_text())
by_img_detr = {}
for p in detr_preds:
    if p["score"] > 0.5:
        by_img_detr.setdefault(p["image_id"], []).append(p)
by_img_rf = {}
for p in acc.results:
    if p["score"] > 0.5:
        by_img_rf.setdefault(p["image_id"], []).append(p)

disagree = sorted(val_coco.image_ids,
                  key=lambda i: -abs(len(by_img_detr.get(i, [])) - len(by_img_rf.get(i, []))))[:3]

def as_xyxy(ps):
    if not ps: return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    b = np.array([[p["bbox"][0], p["bbox"][1], p["bbox"][0]+p["bbox"][2], p["bbox"][1]+p["bbox"][3]] for p in ps])
    l = np.array([maps.cat_to_contiguous.get(p["category_id"], 0) for p in ps])
    s = np.array([p["score"] for p in ps])
    return b, l, s

for img_id in disagree:
    info = val_coco.images[img_id]
    im = np.array(Image.open(val_img_dir / info["file_name"]).convert("RGB"))
    gt = val_coco.anns_by_image[img_id]
    gb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0]+a["bbox"][2], a["bbox"][1]+a["bbox"][3]]
                   for a in gt]).reshape(-1, 4)
    gl = np.array([maps.cat_to_contiguous.get(a["category_id"], 0) for a in gt])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    V.draw_boxes(axes[0], im, gb, gl, class_names=CLASS_NAMES, title=f"GT ({len(gt)})")
    V.draw_boxes(axes[1], im, *as_xyxy(by_img_detr.get(img_id, [])), class_names=CLASS_NAMES, title="DETR-R50")
    V.draw_boxes(axes[2], im, *as_xyxy(by_img_rf.get(img_id, [])), class_names=CLASS_NAMES, title="RF-DETR")
    plt.tight_layout(); plt.show()

# %% [markdown]
# ## What you should have concluded
#
# Write down, before moving to YOLO26:
#
# * headline `AP50` for each model, and the gap;
# * which classes drive the gap (the per-class chart), read **against each
#   class's support**. This is where the gap on this dataset lives: 22 classes
#   under a 503x imbalance, nine of them under 250 train instances. A model that
#   wins by 3 points of macro AP because one 8-instance class went from 0.0 to
#   0.4 has not won anything you can ship;
# * whether the gap survives on the **class-agnostic and pooled** numbers
#   (`cdlab.smallclass.headline_variants`), which are the two headline metrics
#   notebook 01b entitled you to. Macro AP50 is third for a measured reason;
# * **not** `APs` vs `APl`. The multi-scale-attention story is a real mechanism
#   and it is untestable here: valid holds **1** COCO-small and **15**
#   COCO-medium boxes against 1,096 large, so `APs` is a 1-box statistic and
#   `APl` is the AP under another name. If you want the size/shape axis, use the
#   percentile strata on `min_side` and `log_aspect` frozen into
#   `runs/config.json` by 01b, each of which holds ~278 boxes;
# * latency at the same resolution on the same device.
#
# Next: **04_yolo26** - the anchor-free, NMS-free convolutional counterpoint,
# scored by this same harness. The point of that notebook is not "which is
# better" but *where each one's error budget goes*.
