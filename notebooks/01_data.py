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

# %% [markdown]
# ## 4. Profile the dataset -- this predicts your ceiling
#
# Read these four plots as a forecast:
#
# * **class imbalance > ~10x** -> the rare classes will sit near AP 0 for the
#   first many epochs. Report per-class AP, never just the mean.
# * **most boxes in the "small" bucket** -> raw `AP` will look terrible while
#   `AP50` looks fine. That is a localisation-precision problem, not a
#   detection failure, and it is the normal shape for scratch/dent data.
# * **wide aspect-ratio spread** -> scratches are long and thin; a detector with
#   square-ish priors will struggle. DETR has no anchors, so it is comparatively
#   good here - that is a real hypothesis to test in notebook 04.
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
# 480 on Apple silicon, 800 on the 5080. This is a compute decision, and it is
# the biggest single lever on epoch time: the backbone cost is linear in pixels
# but encoder self-attention is quadratic in the feature grid, so 640 -> 480
# (0.56x the pixels) cuts an epoch by roughly 40%.
#
# It costs AP on exactly the objects you care about -- thin scratches lose
# resolution first. Whatever you pick, every model in the lab uses it, and it is
# recorded in runs/config.json so notebooks 02-04 cannot silently disagree.
SHORT_SIDE = 480
MAX_SIZE = int(SHORT_SIDE * 1.6)   # keeps the same aspect-ratio cap as 640/1024

train_ds = D.CocoDetection(
    splits["train"]["images"], splits["train"]["annotations"], maps,
    transforms=D.train_transforms(SHORT_SIDE, MAX_SIZE, normalize=False),  # normalize=False so we can look
    coco=train_coco,
)
V.show_augmentations(train_ds, idx=0, n=8, ncols=4, class_names=maps.names)
plt.show()

# %% [markdown]
# Check the augmentation didn't destroy the label distribution - `RandomIoUCrop`
# can silently drop small objects, which is exactly the class you care about
# here.

# %%
from collections import Counter
before, after = Counter(), Counter()
for i in range(min(120, len(raw_train))):
    before.update(raw_train[i][1]["labels"].tolist())
    after.update(train_ds[i][1]["labels"].tolist())

fig, ax = plt.subplots(figsize=(8, 3))
x = np.arange(NUM_CLASSES)
ax.bar(x - 0.2, [before[i] for i in x], 0.4, label="no aug", color=V.class_color(0))
ax.bar(x + 0.2, [after[i] for i in x], 0.4, label="after train_transforms", color=V.class_color(3))
ax.set_xticks(x); ax.set_xticklabels(maps.names, rotation=30, ha="right", fontsize=8)
ax.set_title("boxes surviving augmentation (120 samples)"); ax.legend()
plt.tight_layout(); plt.show()

survival = sum(after.values()) / max(sum(before.values()), 1)
print(f"box survival rate: {survival:.1%}  (below ~80% -> soften RandomIoUCrop / RandomZoomOut)")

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
# | class imbalance | `stats_train["imbalance_ratio"]` | rare-class AP lags; read per-class AP |
# | % small boxes | `size_split["small"] / n_boxes` | `AP` << `AP50`; use AP50 as headline |
# | train images | `n_images` | under ~2k: freeze the backbone early, expect overfitting by epoch ~30 |
#
# Next: **02_detr_pytorch** - DETR with a hand-written training loop, its own
# Hungarian matcher, and the attention maps.
