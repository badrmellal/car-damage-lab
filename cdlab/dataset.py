"""A COCO detection Dataset that does not quietly corrupt your training run.

Every guard here exists because the naive version has a specific failure mode:

1. grayscale / RGBA / CMYK images  -> channel count != 3, model shape error
2. images with zero annotations    -> `torch.as_tensor([])` is shape [0], not
                                      [0, 4]; torchvision asserts, DETR NaNs
3. w or h == 0 boxes               -> "All bounding boxes should have positive
                                      height and width"
4. boxes past the image border     -> negative-area GIoU
5. plain tensors + v2 transforms   -> the image gets flipped, the boxes DO NOT.
                                      Silent. Costs you 10 mAP. Fixed by
                                      wrapping boxes in tv_tensors.BoundingBoxes
6. raw `category_id` as label       -> off-by-one label space (see coco.py)
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from .coco import CocoData, LabelMaps, load_coco

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CocoDetection(Dataset):
    """Returns ``(image, target)``.

    image  : tv_tensors.Image, float32 in [0, 1] (or normalised if the transform
             says so), 3 channels
    target : dict with
             boxes     tv_tensors.BoundingBoxes, XYXY, absolute pixels, [N, 4]
             labels    int64 [N]  -- contiguous ids, 0..num_classes-1
             image_id  int64 []   -- the ORIGINAL coco image id, needed for eval
             area      float32 [N]
             iscrowd   int64 [N]
             orig_size int64 [2]  -- (h, w) before any resize
    """

    def __init__(
        self,
        image_root: str | Path,
        annotation_file: str | Path,
        maps: LabelMaps,
        transforms: v2.Transform | None = None,
        label_offset: int = 0,
        coco: CocoData | None = None,
    ) -> None:
        self.image_root = Path(image_root)
        self.coco = coco if coco is not None else load_coco(annotation_file)
        self.maps = maps
        self.transforms = transforms
        # 0 for DETR / RF-DETR / YOLO, 1 for torchvision detectors (0 = background)
        self.label_offset = label_offset
        self.ids = self.coco.image_ids

    def __len__(self) -> int:
        return len(self.ids)

    def load_pil(self, idx: int) -> Image.Image:
        info = self.coco.images[self.ids[idx]]
        return Image.open(self.image_root / info["file_name"]).convert("RGB")

    def __getitem__(self, idx: int):
        img_id = self.ids[idx]
        info = self.coco.images[img_id]

        # .convert("RGB") is the fix for guard 1 -- handles L, LA, P, RGBA, CMYK
        pil = Image.open(self.image_root / info["file_name"]).convert("RGB")
        w, h = pil.size

        boxes, labels, areas, iscrowd = [], [], [], []
        for ann in self.coco.anns_by_image.get(img_id, []):
            cid = self.maps.cat_to_contiguous.get(ann["category_id"])
            if cid is None:  # placeholder category
                continue
            bx, by, bw, bh = ann["bbox"]
            x1, y1 = max(bx, 0.0), max(by, 0.0)
            x2, y2 = min(bx + bw, float(w)), min(by + bh, float(h))  # guard 4
            if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:  # guard 3
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(cid + self.label_offset)  # guard 6
            areas.append(ann.get("area", (x2 - x1) * (y2 - y1)))
            iscrowd.append(ann.get("iscrowd", 0))

        # guard 2: explicit shapes so empty images are valid, not crashes
        boxes_t = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target = {
            # guard 5: this wrapper is what makes v2 transforms move the boxes
            "boxes": tv_tensors.BoundingBoxes(boxes_t, format="XYXY", canvas_size=(h, w)),
            "labels": torch.as_tensor(labels, dtype=torch.int64).reshape(-1),
            "image_id": torch.tensor(img_id, dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32).reshape(-1),
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64).reshape(-1),
            "orig_size": torch.tensor([h, w], dtype=torch.int64),
        }

        img = tv_tensors.Image(pil)
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        else:
            img = v2.functional.to_dtype(img, torch.float32, scale=True)
        return img, target


# --------------------------------------------------------------------------
# transforms
# --------------------------------------------------------------------------


def train_transforms(short_side: int = 640, max_size: int = 1024, normalize: bool = True):
    """Detection augmentation that is safe for small datasets.

    Deliberately NOT here: vertical flip (cars have an up), heavy rotation
    (axis-aligned boxes grow and stop matching the damage), mosaic (that is a
    YOLO-loader concept and would make the DETR/YOLO comparison unfair).

    SanitizeBoundingBoxes at the end is mandatory -- RandomIoUCrop can push
    boxes outside the crop and leave zero-area ghosts otherwise.
    """
    tf = [
        v2.RandomPhotometricDistort(p=0.5),
        v2.RandomZoomOut(fill=0, side_range=(1.0, 1.6), p=0.3),
        v2.RandomIoUCrop(),
        v2.RandomHorizontalFlip(p=0.5),
        v2.Resize(short_side, max_size=max_size),
        v2.SanitizeBoundingBoxes(min_size=2),
        v2.ToDtype(torch.float32, scale=True),
    ]
    if normalize:
        tf.append(v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return v2.Compose(tf)


def eval_transforms(short_side: int = 640, max_size: int = 1024, normalize: bool = True):
    tf = [
        v2.Resize(short_side, max_size=max_size),
        v2.ToDtype(torch.float32, scale=True),
    ]
    if normalize:
        tf.append(v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return v2.Compose(tf)


def denormalize(img: torch.Tensor) -> torch.Tensor:
    """Undo Normalize so you can actually look at the tensor."""
    mean = torch.tensor(IMAGENET_MEAN, device=img.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=img.device).view(-1, 1, 1)
    return (img * std + mean).clamp(0, 1)


# --------------------------------------------------------------------------
# batching
# --------------------------------------------------------------------------


def collate_list(batch):
    """torchvision-detector style: keep images as a list of different sizes."""
    return tuple(zip(*batch))


def collate_padded(batch):
    """DETR style: pad to the batch max and hand back a validity mask.

    Returns ``(pixel_values [B,3,H,W], pixel_mask [B,H,W], targets)``.
    The mask is 1 on real pixels, 0 on padding -- the transformer needs it so
    attention never looks at padding, and so positional encodings are correct.

    Each target gains ``size`` = (h, w) of that image *after resize but before
    padding*. DETR normalises its boxes by that size, not by the padded canvas.
    Getting this wrong shifts every box toward the top-left by the pad ratio,
    which looks like "the model is almost learning" for many epochs.
    """
    images, targets = list(zip(*batch))
    targets = [dict(t) for t in targets]
    max_h = max(im.shape[-2] for im in images)
    max_w = max(im.shape[-1] for im in images)

    pixel_values = images[0].new_zeros((len(images), 3, max_h, max_w))
    pixel_mask = torch.zeros((len(images), max_h, max_w), dtype=torch.int64)
    for i, im in enumerate(images):
        h, w = im.shape[-2:]
        pixel_values[i, :, :h, :w] = im
        pixel_mask[i, :h, :w] = 1
        targets[i]["size"] = torch.tensor([h, w], dtype=torch.int64)
    return pixel_values, pixel_mask, targets


def boxes_to_cxcywh_normalized(boxes_xyxy: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """XYXY absolute -> cxcywh normalised to [0,1]. This is DETR's box format."""
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy.reshape(0, 4)
    x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return torch.stack([cx, cy, bw, bh], dim=-1)


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
