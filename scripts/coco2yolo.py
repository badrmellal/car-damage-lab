#!/usr/bin/env python3
"""Convert the COCO export to YOLO format, from the SAME source files.

Why not just download the YOLO export from Roboflow: because then the two
models see two different exports, with potentially different preprocessing and
different train/valid assignments, and notebook 04's comparison silently
becomes a comparison of exports.

    python scripts/coco2yolo.py data/cardamage-v1-coco data/cardamage-v1-yolo

Produces:
    <out>/data.yaml
    <out>/{train,valid,test}/images/*.jpg
    <out>/{train,valid,test}/labels/*.txt      # cls cx cy w h, all normalised
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cdlab.coco import build_label_maps, find_splits, load_coco


def convert(src: Path, dst: Path) -> None:
    splits = find_splits(src)
    assert "train" in splits, f"no train split under {src}"

    maps = build_label_maps(load_coco(splits["train"]["annotations"]))
    dst.mkdir(parents=True, exist_ok=True)

    for split, paths in splits.items():
        coco = load_coco(paths["annotations"])
        img_out = dst / split / "images"
        lbl_out = dst / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        kept = dropped = 0
        for img_id, info in coco.images.items():
            src_img = paths["images"] / info["file_name"]
            if not src_img.exists():
                continue
            shutil.copy2(src_img, img_out / info["file_name"])

            iw, ih = info["width"], info["height"]
            lines = []
            for ann in coco.anns_by_image.get(img_id, []):
                cid = maps.cat_to_contiguous.get(ann["category_id"])
                if cid is None:
                    continue
                x, y, w, h = ann["bbox"]
                # same clamp + degenerate filter as cdlab.dataset.CocoDetection,
                # so YOLO trains on exactly the boxes DETR trained on
                x1, y1 = max(x, 0.0), max(y, 0.0)
                x2, y2 = min(x + w, float(iw)), min(y + h, float(ih))
                if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:
                    dropped += 1
                    continue
                cx, cy = (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih
                bw, bh = (x2 - x1) / iw, (y2 - y1) / ih
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                kept += 1

            # An empty .txt is meaningful in YOLO: "this image is a true
            # negative". Write it rather than skipping the file.
            (lbl_out / (Path(info["file_name"]).stem + ".txt")).write_text("\n".join(lines))

        print(f"{split:<6} {len(coco.images):>5} images, {kept:>6} boxes kept, {dropped} degenerate dropped")

    yaml = [f"path: {dst.resolve()}", "train: train/images", "val: valid/images"]
    if "test" in splits:
        yaml.append("test: test/images")
    yaml += ["names:"] + [f"  {i}: {n}" for i, n in enumerate(maps.names)]
    (dst / "data.yaml").write_text("\n".join(yaml) + "\n")
    print("\nwrote", dst / "data.yaml")
    print("class order matches cdlab contiguous ids:", maps.names)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
