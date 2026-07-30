# %% [markdown]
# # 01 - Data: get it, distrust it, look at it
#
# Goal of this notebook: end with a `torch.utils.data.Dataset` you have
# personally verified, plus a written-down profile of the dataset that tells you
# what score to expect before you train anything.
#
# The single highest-return habit in detection work is that **you look at the
# boxes before you look at the loss.** Most "the model doesn't learn" bugs are
# label-space or transform bugs that are obvious in a 4x2 image grid.

# %%
import sys, os, json
from pathlib import Path

# make `cdlab` importable when running from notebooks/
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import matplotlib.pyplot as plt

from cdlab import coco as C, dataset as D, viz as V
from cdlab.device import check_env, seed_everything

seed_everything(0)
env = check_env()
print(env)
assert env.ok, "fix the environment before continuing -- see the notes above"

# %% [markdown]
# ## 1. Download the dataset -- in COCO format, not YOLO
#
# This matters. `rfdetr` (notebook 03) and the HuggingFace DETR loader
# (notebook 02) both consume **COCO JSON**. A YOLO export gives you `.txt`
# label files and a `data.yaml`, which neither can read - you'd get a
# `FileNotFoundError` on `_annotations.coco.json` in the first training call.
#
# We convert to YOLO format later, once, from this same COCO source, so the two
# models are guaranteed to see identical data.

# %%
API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")
assert API_KEY, "export ROBOFLOW_API_KEY=... (Roboflow -> Settings -> API keys)"

from roboflow import Roboflow

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("curacel-ai").project("car-damage-detection-5ioys")

# Don't hardcode version(1). Look at what exists -- versions differ in
# augmentation and preprocessing, and that alone can move mAP by 10 points.
# (Attribute names drift between roboflow releases, hence the getattrs.)
for v in project.versions():
    vid = str(getattr(v, "version", "?")).rstrip("/").split("/")[-1]
    print(f"v{vid:<4} name={getattr(v, 'name', '?')!r:<28} images={getattr(v, 'images', '?')} "
          f"splits={getattr(v, 'splits', '?')}")

# %%
VERSION = int(os.environ.get("RF_VERSION", 1))
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

ds = project.version(VERSION).download("coco", location=str(DATA_DIR / f"cardamage-v{VERSION}-coco"))
DATASET_DIR = Path(ds.location)
print("->", DATASET_DIR)

# %%
splits = C.find_splits(DATASET_DIR)
for name, paths in splits.items():
    n_img = len(list(paths["images"].glob("*.jpg"))) + len(list(paths["images"].glob("*.png")))
    print(f"{name:<6} images={n_img:<5} ann={paths['annotations'].name}")

assert "train" in splits and "valid" in splits, "need a train and a valid split"

# %% [markdown]
# ## 2. The label-space trap
#
# Roboflow's COCO export puts a **supercategory placeholder at `category_id`
# 0** - it is named after the project and has zero annotations. If you use
# `ann["category_id"]` directly as your label:
#
# * transformer detectors get an `N+1`-wide label space where index 0 is never
#   populated, so one logit is dead weight and every class is shifted by one;
# * torchvision detectors collide with the reserved background class 0.
#
# `build_label_maps` drops empty categories and gives you three explicit label
# spaces so nothing gets silently confused later.

# %%
train_coco = C.load_coco(splits["train"]["annotations"])
val_coco = C.load_coco(splits["valid"]["annotations"])
print(train_coco, "\n", val_coco)

print("\nraw categories straight out of the JSON:")
for cid, cat in sorted(train_coco.categories.items()):
    print(f"  category_id={cid:<3} name={cat['name']!r} supercategory={cat.get('supercategory')!r}")

maps = C.build_label_maps(train_coco)
print("\n" + maps.summary())
NUM_CLASSES = maps.num_classes

# %% [markdown]
# ## 3. Integrity check before training, not after
#
# Zero-area boxes make `torchvision` assert and make DETR's GIoU produce NaN.
# Boxes outside the canvas produce negative-area unions. Find them now.

# %%
for name in ("train", "valid"):
    c = train_coco if name == "train" else val_coco
    problems = C.integrity_report(c, splits[name]["images"])
    print(f"--- {name} ---")
    print("  clean" if not problems else "\n".join("  ! " + p for p in problems))

# `integrity_report` says "14 boxes with width or height <= 1px" on train and
# leaves it there. Which annotations they are turns out to matter more than the
# count, so name them: they are 1x1 px (not zero-width), and ALL FOURTEEN belong to
# `medium-Bodypanel-Dent`, whose entire train support is 14. `CocoDetection` guard 3
# drops every one, and the class has 0 valid and 0 test boxes, so it is not a
# low-support class -- it has no usable box anywhere and can never receive a
# gradient or be scored. `build_label_maps` still keeps it (it counts json
# annotations, not post-guard boxes), so the label space is 22 wide while only 21
# classes are learnable. Do not read its AP as a low score; read it as absent.
_degen = {}
for _cid, _n in [(a["category_id"], 1) for anns in train_coco.anns_by_image.values()
                 for a in anns if a["bbox"][2] <= 1 or a["bbox"][3] <= 1]:
    _degen[train_coco.categories[_cid]["name"]] = _degen.get(train_coco.categories[_cid]["name"], 0) + _n
_sup = C.dataset_stats(train_coco, maps)["per_class"] if _degen else {}
for _name, _n in sorted(_degen.items(), key=lambda kv: -kv[1]):
    print(f"  ! degenerate (<=1px) boxes: {_n} of {_name!r}'s {_sup.get(_name, 0)} train "
          f"annotations{' -- ALL of them, the class is effectively unlabelled' if _n == _sup.get(_name) else ''}")

# %% [markdown]
# ## 4. Profile the dataset -- this predicts your ceiling
#
# Read these four plots as a forecast. The numbers below are the ones this
# export actually produces (measured, not assumed -- an earlier revision of this
# cell forecast a small-object problem and was wrong on every count):
#
# * **class imbalance ~503x** (`front-bumper-dent` 4,025 boxes vs
#   `Major-Rear-Bumper-Dent` 8) -> the tail classes sit near AP 0 for a long
#   time, and several have single-digit *valid* support so their AP is a coin
#   flip rather than a measurement. Report per-class AP with its support count,
#   never just the mean. **This is the bottleneck on this dataset.**
# * **almost every box is COCO-`large`** -- 97.3% train / 98.6% valid, and the
#   median box covers **25.6% of the frame**. These are *panel-level* labels
#   (`front-bumper-dent`, `doorouter-dent`, `bonnet-dent`): the box bounds the
#   whole panel, not the damage mark. Two consequences: `APs` rests on 1 valid
#   box and `APm` on 15, so **neither is estimable** and a mean over them is
#   misleading (`APl` simply *is* the AP); and localisation is geometrically
#   easy, because a large box is IoU-forgiving. Expect `AP50` high, `AP75`
#   interpretable and *not* the ceiling, and `loss_bbox` / `loss_giou` to
#   converge early. The task is closer to "which panel is damaged, and how" than
#   to fine-grained damage detection.
# * **aspect ratio is mildly elongated and symmetric** -- median
#   `log2(w/h) = 0.00`, 22.7% of boxes at >=2:1, 5.7% at >=3:1. Worth an
#   aspect-ratio stratum *with its support count* (notebook 01b derives the
#   cuts), but it is not the headline and these are panels, not thin scratches:
#   the scratch classes hold 51 of 22,006 train annotations, and none at all in
#   valid. Anchor-free vs
#   anchor-based priors is still a fair question for notebook 04, just a much
#   smaller effect than the old framing claimed.
# * **many boxes per image** -> DETR uses 100 object queries by default; if the
#   max here is far under that you have plenty of headroom.

# %%
stats_train = C.dataset_stats(train_coco, maps)
stats_val = C.dataset_stats(val_coco, maps)

V.plot_dataset_stats(stats_train, "train")
plt.show()
V.plot_dataset_stats(stats_val, "valid")
plt.show()

print("train size buckets:", stats_train["size_split"])
print("common image sizes:", stats_train["img_sizes"])

# The forecast above turns on three numbers, so print them rather than trusting
# the prose. `rel_areas` is box area / image area -- the readable version of
# "COCO-large" once every image is the same 640x640.
for nm, st in (("train", stats_train), ("valid", stats_val)):
    sp = st["size_split"]
    n = max(len(st["areas"]), 1)
    ar = np.log2(np.asarray(st["aspects"]))
    print(f"{nm:>6}: large {sp['large']}/{n} = {sp['large'] / n:.1%}  "
          f"medium {sp['medium']}  small {sp['small']}  |  "
          f"median box = {np.median(st['rel_areas']):.1%} of the frame  |  "
          f"|log2(w/h)|>=1: {(np.abs(ar) >= 1).mean():.1%}  (median {np.median(ar):+.2f})")
print("-> APs/APm are arithmetic on a handful of boxes, not measurements. Do not headline a mean "
      "over them; notebook 01b derives percentile strata that do have support.")
# Reconciliation, because the prose above and this print disagree by design.
# `dataset_stats` counts EVERY json annotation (train 22,006), including the 14
# degenerate 1x1 boxes flagged in section 3. All 14 are 1x1, so all 14 land in
# `small`: this prints train small=26 and large 97.2%, while README/BENCHMARK quote
# 12 and 97.3% off the 21,992 degenerate-excluded box measurement. Both are right;
# the denominator is the difference, and `small` is the only bucket it moves.
_nd = sum(_degen.values())
print(f"   (train small={stats_train['size_split']['small']} counts the {_nd} degenerate <=1px boxes; "
      f"excluding them gives {stats_train['size_split']['small'] - _nd} over "
      f"{stats_train['n_boxes'] - _nd} boxes -- BENCHMARK.md section 0a keeps this bookkeeping)")

# %% [markdown]
# ### Does the val split look like the train split?
#
# If the class proportions differ a lot, your val mAP is measuring the split,
# not the model.

# %%
names = list(stats_train["per_class"])
tr = np.array([stats_train["per_class"].get(n, 0) for n in names], dtype=float)
va = np.array([stats_val["per_class"].get(n, 0) for n in names], dtype=float)

fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(len(names))
ax.bar(x - 0.2, tr / tr.sum(), 0.4, label="train", color=V.class_color(0))
ax.bar(x + 0.2, va / max(va.sum(), 1), 0.4, label="valid", color=V.class_color(1))
ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("share of boxes"); ax.legend(); ax.set_title("class distribution: train vs valid")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Build the PyTorch Dataset and look at raw tensors
#
# `CocoDetection` in `cdlab/dataset.py` is deliberately readable - open it. The
# comment block at the top lists the six failure modes it guards against, all of
# which are silent in the naive version.

# %%
raw_train = D.CocoDetection(
    splits["train"]["images"], splits["train"]["annotations"], maps,
    transforms=None, coco=train_coco,
)

img, tgt = raw_train[0]
print("image :", type(img).__name__, tuple(img.shape), img.dtype, f"range [{img.min():.3f}, {img.max():.3f}]")
for k, v in tgt.items():
    print(f"  {k:<10}", type(v).__name__, tuple(v.shape), v.dtype)
print("\nboxes (XYXY absolute px):\n", tgt["boxes"][:4])
print("labels (contiguous ids):", tgt["labels"][:8].tolist(), "->",
      [maps.names[i] for i in tgt["labels"][:8].tolist()])
print("canvas_size carried by the tv_tensor:", tgt["boxes"].canvas_size)

# %% [markdown]
# `tgt["boxes"]` is a `tv_tensors.BoundingBoxes`, not a plain tensor. That
# subclass is what makes `torchvision.transforms.v2` transform the boxes
# alongside the pixels. With a plain tensor the image flips and **the boxes do
# not** - no error, no warning, roughly -10 mAP. Prove it to yourself:

# %%
from torchvision.transforms import v2
from torchvision import tv_tensors

flip = v2.RandomHorizontalFlip(p=1.0)

good_img, good_tgt = flip(img, {"boxes": tgt["boxes"]})
stripped = tgt["boxes"].clone().as_subclass(torch.Tensor)   # same numbers, no wrapper
bad_img, bad_tgt = flip(img, {"boxes": stripped})

print("wrapped :", good_tgt["boxes"][0].tolist())
print("stripped:", bad_tgt["boxes"][0].tolist(), " <- identical to the input, silently")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
V.draw_boxes(axes[0], img, tgt["boxes"], tgt["labels"], class_names=maps.names, title="original")
V.draw_boxes(axes[1], good_img, good_tgt["boxes"], tgt["labels"], class_names=maps.names,
             title="flipped, BoundingBoxes -> boxes follow")
V.draw_boxes(axes[2], bad_img, bad_tgt["boxes"], tgt["labels"], class_names=maps.names,
             title="flipped, plain tensor -> boxes DO NOT follow")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Ground truth, at a glance

# %%
V.show_samples(raw_train, n=8, ncols=4, class_names=maps.names)
plt.show()

# %% [markdown]
# ## 7. Augmentation: watch the boxes survive the pipeline
#
# `SHORT_SIDE` is a **protocol decision**, not a hyperparameter you tune per
# model. Every model in this lab trains and evaluates at the same input scale,
# otherwise notebook 04's comparison is measuring resolution.

# %%
# 616 = 11 x 56, and that is not an arbitrary number. Two facts pin it:
#
#   1. This export is UNIFORMLY 640x640 -- verified above, every image in all
#      three splits. So 640 is a CEILING: training above it upsamples and only
#      burns compute, training below it discards real signal.
#   2. RF-DETR requires its input side to be a multiple of 56 (patch/window
#      constraint). 616 is the largest legal value at or below 640.
#
# Picking 616 means DETR, RF-DETR and YOLO are all fed byte-identical 616x616
# tensors -- the resolution confound is *controlled*, not merely disclosed. An
# earlier version of this notebook used 480 to make MPS training tractable, which
# threw away 22% of the linear resolution (480/616 = 0.779) and 39% of the pixels
# for no reason once training moved to a CUDA box. (Against the native 640 it is
# 25% and 44%. The "8%" an earlier revision of this comment quoted matches no pair
# of these numbers at all -- 616 vs 640 is 3.75%.)
SHORT_SIDE = 616
MAX_SIZE = 1024        # never binds on a square export; kept for other datasets

assert SHORT_SIDE % 56 == 0, "RF-DETR needs a multiple of 56; notebook 03 will disagree otherwise"

train_ds = D.CocoDetection(
    splits["train"]["images"], splits["train"]["annotations"], maps,
    transforms=D.train_transforms(SHORT_SIDE, MAX_SIZE, normalize=False),  # normalize=False so we can look
    coco=train_coco,
)
V.show_augmentations(train_ds, idx=0, n=8, ncols=4, class_names=maps.names)
plt.show()

# %% [markdown]
# Check the augmentation didn't destroy the label distribution. The textbook
# worry about `RandomIoUCrop` is that it silently drops small objects -- **that
# is not the risk on this dataset**, where the median box already covers a
# quarter of the frame. The risk here is the opposite one: a crop can slice a
# panel-sized box in half and hand back a **truncated box still labelled as the
# whole panel**, so the model is taught that half a bonnet is a `bonnet-dent`
# with those coordinates. `SanitizeBoundingBoxes` only removes what left the
# canvas entirely; a box clipped to 40% of its original extent survives and
# looks perfectly healthy in the count below. So read the survival rate *and*
# look at the crops above: total count is not the thing that degrades here.

# %%
from collections import Counter
before, after = Counter(), Counter()
rel_before, rel_after = [], []


def _rel_areas(img_t, tgt):
    """Box area as a fraction of the canvas -- comparable across the resize."""
    h, w = img_t.shape[-2:]
    b = tgt["boxes"].as_subclass(torch.Tensor)
    return ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (h * w)).tolist()


for i in range(min(120, len(raw_train))):
    im0, t0 = raw_train[i]
    im1, t1 = train_ds[i]
    before.update(t0["labels"].tolist())
    after.update(t1["labels"].tolist())
    rel_before += _rel_areas(im0, t0)
    rel_after += _rel_areas(im1, t1)

fig, ax = plt.subplots(figsize=(8, 3))
x = np.arange(NUM_CLASSES)
ax.bar(x - 0.2, [before[i] for i in x], 0.4, label="no aug", color=V.class_color(0))
ax.bar(x + 0.2, [after[i] for i in x], 0.4, label="after train_transforms", color=V.class_color(3))
ax.set_xticks(x); ax.set_xticklabels(maps.names, rotation=30, ha="right", fontsize=8)
ax.set_title("boxes surviving augmentation (120 samples)"); ax.legend()
plt.tight_layout(); plt.show()

survival = sum(after.values()) / max(sum(before.values()), 1)
print(f"box survival rate: {survival:.1%}  (below ~80% -> soften RandomIoUCrop / RandomZoomOut)")

# The truncation channel, which the count above cannot see. If the median box
# gets much smaller relative to the canvas, crops are cutting panels in half and
# the surviving labels are describing partial panels.
mb, ma = float(np.median(rel_before)), float(np.median(rel_after))
print(f"median box as a share of the canvas: {mb:.1%} -> {ma:.1%} "
      f"({ma / max(mb, 1e-9):.2f}x)   [RandomZoomOut shrinks boxes legitimately; "
      "RandomIoUCrop truncating them does not]")

# %% [markdown]
# ## 8. DataLoader and the two collate strategies
#
# Detection batches are ragged: different image sizes, different box counts.
# Two ways to handle it, and they map to two model families:
#
# * `collate_list` - keep a Python list of tensors. torchvision detectors.
# * `collate_padded` - pad to the batch max and return a `pixel_mask`. This is
#   what DETR needs: the transformer must not attend to padding, and the 2D
#   positional encoding is computed from the mask.

# %%
from torch.utils.data import DataLoader

# On macOS + MPS keep workers low; fork + MPS deadlocks in notebooks are common.
NUM_WORKERS = 0 if env.device.type == "mps" else 4
BATCH_SIZE = 4

train_ds_norm = D.CocoDetection(
    splits["train"]["images"], splits["train"]["annotations"], maps,
    transforms=D.train_transforms(SHORT_SIDE, MAX_SIZE, normalize=True), coco=train_coco,
)
loader = DataLoader(train_ds_norm, batch_size=BATCH_SIZE, shuffle=True,
                    collate_fn=D.collate_padded, num_workers=NUM_WORKERS)

pixel_values, pixel_mask, targets = next(iter(loader))
print("pixel_values", tuple(pixel_values.shape), pixel_values.dtype)
print("pixel_mask  ", tuple(pixel_mask.shape), "-> real pixels per image:", pixel_mask.flatten(1).sum(1).tolist())
print("targets     ", [tuple(t['boxes'].shape) for t in targets])

# %% [markdown]
# Look at the mask. The black band is padding the transformer must ignore.

# %%
fig, axes = plt.subplots(2, BATCH_SIZE, figsize=(3.1 * BATCH_SIZE, 6.4))
for i in range(BATCH_SIZE):
    V.draw_boxes(axes[0, i], D.denormalize(pixel_values[i]), targets[i]["boxes"],
                 targets[i]["labels"], class_names=maps.names, title=f"padded sample {i}")
    axes[1, i].imshow(pixel_mask[i].numpy(), cmap="gray", vmin=0, vmax=1)
    axes[1, i].set_xticks([]); axes[1, i].set_yticks([]); axes[1, i].set_title("pixel_mask", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9. How fast can you actually feed the GPU?
#
# If the loader is slower than the model step, no amount of GPU matters.

# %%
import time
t0 = time.perf_counter(); n = 0
for i, batch in enumerate(loader):
    n += batch[0].shape[0]
    if i >= 20: break
dt = time.perf_counter() - t0
print(f"{n/dt:.1f} images/s from the DataLoader (workers={NUM_WORKERS})")

# %% [markdown]
# ## 10. Freeze the config
#
# Everything downstream reads this file. One source of truth for paths, label
# maps and the input scale, so notebooks 02-06 cannot drift apart.

# %%
config = {
    "dataset_dir": str(DATASET_DIR),
    "version": VERSION,
    "splits": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in splits.items()},
    "class_names": maps.names,
    "cat_to_contiguous": {str(k): v for k, v in maps.cat_to_contiguous.items()},
    "contiguous_to_cat": {str(k): v for k, v in maps.contiguous_to_cat.items()},
    "num_classes": NUM_CLASSES,
    "short_side": SHORT_SIDE,
    "max_size": MAX_SIZE,
    "batch_size": BATCH_SIZE,
    "stats": {"train": stats_train["size_split"], "valid": stats_val["size_split"],
              "train_per_class": stats_train["per_class"], "valid_per_class": stats_val["per_class"]},
}
cfg_path = ROOT / "runs" / "config.json"
cfg_path.parent.mkdir(exist_ok=True)
cfg_path.write_text(json.dumps(config, indent=2))
print("wrote", cfg_path)

# %% [markdown]
# ### What to write down before moving on
#
# From the plots above, note your expected difficulty:
#
# | signal | value | consequence |
# |---|---|---|
# | class imbalance | `stats_train["imbalance_ratio"]` (~503x) | **the bottleneck.** Tail-class AP lags for a long time; read per-class AP *with its valid support*, and treat single-digit-support classes as unrankable rather than as a low score |
# | % COCO-`large` boxes | `size_split["large"] / n_boxes` (~97%) | localisation is the easy half. `AP50` high, `AP75` interpretable and not the ceiling, box losses converge early. `APs`/`APm` rest on 1 and 15 valid boxes -> **not estimable**, so the headline must not be a mean over them; `APl` is just the AP again |
# | % boxes >=2:1 | 22.7% | an aspect-ratio stratum is worth reporting *with n*, not headlining. Not "thin scratches" -- the scratch classes are 51 of 22,006 train annotations and 0 of 1,112 valid ones |
# | train images | `n_images` (15,166) | not a small-data regime: the backbone-freezing and epoch-30-overfitting advice written for <2k-image sets does not transfer. The overfitting risk that *is* real is per-class, on the tail |
#
# The one thing that would change this forecast: a re-export at a different
# Roboflow version. Every number here is a property of v1, so re-run this cell
# rather than trusting the prose if `RF_VERSION` changes.
#
# Next: **01b_metric_choice** - which of these metrics you are entitled to
# report, decided from the label file before any GPU time. Then
# **02_detr_pytorch** - DETR with a hand-written training loop, its own
# Hungarian matcher, and the attention maps.
