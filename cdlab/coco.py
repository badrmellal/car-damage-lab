"""COCO JSON loading, label remapping, statistics, and integrity checks.

Roboflow's COCO export has a quirk that silently poisons training:
category_id 0 is a *supercategory* placeholder (usually named after the
project, e.g. "car-damage"), and the real classes start at id 1. If you feed
`ann["category_id"]` straight into a model you get an off-by-one label space,
and for torchvision detectors you also collide with the reserved background
class. `build_label_maps` handles this explicitly instead of hoping.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CocoData:
    """A parsed COCO detection JSON with the lookups we actually use."""

    path: Path
    images: dict[int, dict]
    anns_by_image: dict[int, list[dict]] = field(default_factory=dict)
    categories: dict[int, dict] = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def image_ids(self) -> list[int]:
        return sorted(self.images)

    @property
    def n_annotations(self) -> int:
        return sum(len(v) for v in self.anns_by_image.values())

    def __repr__(self) -> str:
        return (
            f"CocoData({self.path.name}: {len(self.images)} images, "
            f"{self.n_annotations} boxes, {len(self.categories)} categories)"
        )


def load_coco(json_path: str | Path) -> CocoData:
    json_path = Path(json_path)
    with json_path.open() as f:
        raw = json.load(f)

    images = {img["id"]: img for img in raw["images"]}
    categories = {c["id"]: c for c in raw.get("categories", [])}

    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in raw.get("annotations", []):
        anns_by_image[ann["image_id"]].append(ann)
    for img_id in images:
        anns_by_image.setdefault(img_id, [])

    return CocoData(json_path, images, dict(anns_by_image), categories, raw)


# --------------------------------------------------------------------------
# label spaces
# --------------------------------------------------------------------------


@dataclass
class LabelMaps:
    """Three label spaces, kept explicit so nothing gets confused later.

    - ``category_id``  : whatever is in the COCO JSON (Roboflow: 1..N, with a
                         junk id 0)
    - ``contiguous``   : 0..N-1, what transformer detectors (DETR/RF-DETR/HF)
                         and YOLO want
    - ``torchvision``  : 1..N, because torchvision detectors reserve 0 for
                         background
    """

    names: list[str]  # indexed by contiguous id
    cat_to_contiguous: dict[int, int]
    contiguous_to_cat: dict[int, int]
    dropped: list[tuple[int, str]]  # (category_id, name) placeholders removed

    @property
    def num_classes(self) -> int:
        return len(self.names)

    def to_torchvision(self, contiguous_id: int) -> int:
        return contiguous_id + 1

    def summary(self) -> str:
        lines = [f"{self.num_classes} classes (contiguous id -> name / coco category_id):"]
        for i, n in enumerate(self.names):
            lines.append(f"  {i:>2} -> {n!r:<24} (category_id={self.contiguous_to_cat[i]})")
        if self.dropped:
            lines.append(f"dropped placeholder categories: {self.dropped}")
        return "\n".join(lines)


def build_label_maps(coco: CocoData, drop_unused: bool = True) -> LabelMaps:
    """Collapse the COCO category space to contiguous ids, dropping placeholders.

    A category is treated as a placeholder if it has zero annotations
    (Roboflow's id-0 supercategory always does).
    """
    counts = Counter(a["category_id"] for anns in coco.anns_by_image.values() for a in anns)

    keep, dropped = [], []
    for cat_id in sorted(coco.categories):
        name = coco.categories[cat_id].get("name", str(cat_id))
        if drop_unused and counts.get(cat_id, 0) == 0:
            dropped.append((cat_id, name))
        else:
            keep.append((cat_id, name))

    cat_to_contiguous = {cat_id: i for i, (cat_id, _) in enumerate(keep)}
    return LabelMaps(
        names=[name for _, name in keep],
        cat_to_contiguous=cat_to_contiguous,
        contiguous_to_cat={i: cat_id for cat_id, i in cat_to_contiguous.items()},
        dropped=dropped,
    )


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------


def dataset_stats(coco: CocoData, maps: LabelMaps) -> dict:
    """Everything you want to know before you waste an hour of GPU time."""
    per_class = Counter()
    areas, aspects, rel_areas, widths, heights = [], [], [], [], []
    boxes_per_image = []
    img_sizes = Counter()

    for img_id, img in coco.images.items():
        iw, ih = img["width"], img["height"]
        img_sizes[(iw, ih)] += 1
        anns = coco.anns_by_image.get(img_id, [])
        boxes_per_image.append(len(anns))
        for ann in anns:
            cid = maps.cat_to_contiguous.get(ann["category_id"])
            if cid is None:
                continue
            per_class[maps.names[cid]] += 1
            _, _, w, h = ann["bbox"]
            widths.append(w)
            heights.append(h)
            areas.append(max(w * h, 1e-6))
            # guard both sides: a degenerate w=0 box would otherwise give
            # aspect 0 and blow up log2 in the plots
            aspects.append(max(w, 1e-6) / max(h, 1e-6))
            rel_areas.append((w * h) / max(iw * ih, 1e-6))

    # COCO's own small/medium/large split, on absolute pixel area
    small = sum(a < 32**2 for a in areas)
    medium = sum(32**2 <= a < 96**2 for a in areas)
    large = sum(a >= 96**2 for a in areas)

    return {
        "n_images": len(coco.images),
        "n_boxes": sum(boxes_per_image),
        "per_class": dict(per_class.most_common()),
        "boxes_per_image": boxes_per_image,
        "areas": areas,
        "rel_areas": rel_areas,
        "aspects": aspects,
        "widths": widths,
        "heights": heights,
        "img_sizes": dict(img_sizes.most_common(5)),
        "size_split": {"small": small, "medium": medium, "large": large},
        "empty_images": sum(1 for n in boxes_per_image if n == 0),
        "imbalance_ratio": (
            max(per_class.values()) / max(min(per_class.values()), 1) if per_class else 0.0
        ),
    }


def integrity_report(coco: CocoData, image_root: str | Path | None = None) -> list[str]:
    """Return a list of problems. Empty list means the split is clean."""
    problems: list[str] = []

    degenerate = crowd = out_of_bounds = neg_origin = 0
    for img_id, anns in coco.anns_by_image.items():
        img = coco.images[img_id]
        iw, ih = img["width"], img["height"]
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                degenerate += 1
            if x < -1 or y < -1:
                neg_origin += 1
            if x + w > iw + 1 or y + h > ih + 1:
                out_of_bounds += 1
            if ann.get("iscrowd", 0):
                crowd += 1

    if degenerate:
        problems.append(
            f"{degenerate} boxes with width or height <= 1px -- torchvision asserts on these, "
            "DETR turns them into NaN GIoU. They are filtered by CocoDetection."
        )
    if out_of_bounds:
        problems.append(f"{out_of_bounds} boxes extend past the image border (clamped on load).")
    if neg_origin:
        problems.append(f"{neg_origin} boxes start at a negative coordinate (clamped on load).")
    if crowd:
        problems.append(f"{crowd} boxes are iscrowd=1 -- excluded from mAP by COCOeval.")

    empty = sum(1 for v in coco.anns_by_image.values() if not v)
    if empty:
        problems.append(
            f"{empty}/{len(coco.images)} images have no annotations. Keep them (they are real "
            "negatives and DETR handles empty targets), but check they are not mislabels."
        )

    if image_root is not None:
        root = Path(image_root)
        missing = [img["file_name"] for img in coco.images.values() if not (root / img["file_name"]).exists()]
        if missing:
            problems.append(f"{len(missing)} image files referenced but missing on disk, e.g. {missing[:3]}")

    return problems


def find_splits(dataset_dir: str | Path) -> dict[str, dict[str, Path]]:
    """Locate train/valid/test dirs and their `_annotations.coco.json`."""
    root = Path(dataset_dir)
    splits: dict[str, dict[str, Path]] = {}
    for name in ("train", "valid", "val", "test"):
        d = root / name
        if not d.is_dir():
            continue
        ann = d / "_annotations.coco.json"
        if not ann.exists():
            candidates = list(d.glob("*.json"))
            if not candidates:
                continue
            ann = candidates[0]
        splits["valid" if name == "val" else name] = {"images": d, "annotations": ann}
    return splits
