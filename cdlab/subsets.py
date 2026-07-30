"""Fractional training subsets, and the data-efficiency curve they produce.

Why this file exists: on a fixed export -- 15,166 train / 773 valid / 387 test
images here -- the headline table answers "which model scores highest", which is
the question nobody is actually paying for. The business question is "should I
pay to label 2000 more images",
and the only honest way to answer it is to train the same recipe on 10 / 25 /
50 / 100% of the train split and look at where the curve bends. It also
separates architecture from pretraining: a model that is already at 90% of its
final AP50 with 10% of the data is riding its pretrained weights, not its
decoder.

Three failure modes this module exists to prevent:

1. **Subsampling the val split too.** The val split is written through
   untouched and byte-identical at every fraction (see `_mirror_split`). If it
   shrank with train, the left end of the curve would mix "less training data"
   with "noisier measurement" -- exactly where AP is smallest and the CI is
   widest -- and early stopping would be selecting on a different dataset at
   every point. The curve would then be uninterpretable in the one region it
   exists to explain.

2. **Uniform random sampling wiping out a rare class.** At 10% a class with 40
   boxes can land at 0. `cdlab.coco.build_label_maps` drops categories with
   zero annotations, so the *contiguous label space silently shifts* and the
   model trained on that subset is not comparable to any other run -- and its
   YOLO class indices no longer match DETR's. `write_subset` asserts the label
   space is identical to the source rather than trusting the sampler.

3. **Non-nested subsets.** 10% ⊄ 25% means each point is a different dataset
   and a dip in the curve can be composition rather than data volume. The
   sampler here is nested by construction: it never un-selects.

Exact stratification is impossible: an image carries several classes at once,
so satisfying a rare class's quota drags in boxes of common classes you did not
ask for. Nothing here pretends otherwise -- `SubsetReport` prints achieved vs
target per class, and that gap is the honest error bar on the word
"stratified".

CLI:

    python -m cdlab.subsets data/cardamage-v1-coco data/subsets \\
        --fractions 0.1 0.25 0.5 1.0 --seed 0 --yolo data/subsets-yolo
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Hashable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .coco import CocoData, LabelMaps, build_label_maps, find_splits, load_coco
from .viz import _finite, class_color

# The sampler treats "image with no annotations" as one more thing to keep in
# proportion. Real negatives are training signal for DETR's no-object class and
# for YOLO's background, and a subset that quietly drops them all is a
# different dataset, not a smaller one.
EMPTY_SLOT = "(no annotations)"


def frac_dir_name(fraction: float) -> str:
    """0.1 -> 'frac010'. Zero-padded so the dirs sort in curve order.

    Fractions that are not a whole percent keep their decimals after a ``p``:
    0.125 -> 'frac012p5', 0.104 -> 'frac010p4'. Rounding everything to an
    integer percent (the old behaviour) is lossy in both directions -- 0.125
    came back off the x-axis as 13%, and 0.10 and 0.104 collided into the same
    `frac010` directory, where the second run silently overwrote the first.
    """
    pct = round(float(fraction) * 100.0, 6)
    if abs(pct - round(pct)) < 1e-9:
        return f"frac{int(round(pct)):03d}"
    whole, _, dec = f"{pct:.6f}".rstrip("0").partition(".")
    return f"frac{int(whole):03d}p{dec}"


_FRAC_DIR_RE = re.compile(r"frac(\d+)(?:p(\d+))?$")


def frac_from_dir_name(name: str) -> float | None:
    """Inverse of `frac_dir_name`, tolerant of a `_seed<k>` suffix. None if the
    directory is not a fraction directory at all."""
    m = _FRAC_DIR_RE.fullmatch(name.split("_")[0])
    if m is None:
        return None
    return float(f"{int(m.group(1))}.{m.group(2) or 0}") / 100.0


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------


@dataclass
class _Cluster:
    """One sampling unit: an image, or a group of near-duplicate images.

    Roboflow exports 2-3 augmented copies of the same source photograph. If
    those land on opposite sides of a subset boundary the "10%" subset really
    contains 14% of the *information*. Pass `groups` to sample whole clusters.
    """

    key: Hashable
    image_ids: list[int] = field(default_factory=list)
    counts: np.ndarray = field(default=None, repr=False)  # [K+1], last slot = empty images

    @property
    def n_images(self) -> int:
        return len(self.image_ids)


@dataclass
class SubsetReport:
    """What was actually sampled, versus what stratification asked for."""

    fraction: float
    seed: int
    image_ids: list[int] = field(repr=False)
    class_names: list[str] = field(repr=False)
    per_class_target: list[float] = field(repr=False)
    per_class_achieved: list[int] = field(repr=False)
    source_n_images: int = 0
    source_n_boxes: int = 0
    n_clusters: int = 0
    out_dir: Path | None = None
    # Source counts per slot, so the CLASS PRIOR can be compared rather than
    # only the absolute counts. Proportional stratification does not preserve
    # the prior at small fractions (see `select_nested`), and the prior shift is
    # a confound sitting directly on top of the thing the curve measures.
    per_class_source: list[int] = field(default_factory=list, repr=False)
    # How much of the image budget was spent before every quota was met, i.e.
    # whether the loop ran out of budget mid-stratification.
    quota_unmet: bool = False

    @property
    def n_images(self) -> int:
        return len(self.image_ids)

    @property
    def n_boxes(self) -> int:
        # last slot counts empty images, not boxes
        return int(sum(self.per_class_achieved[:-1]))

    def class_shares(self) -> tuple[list[float], list[float]]:
        """(subset share, source share) per class slot -- the class prior."""
        sub_total = float(sum(self.per_class_achieved)) or 1.0
        src_total = float(sum(self.per_class_source)) or 1.0
        sub = [a / sub_total for a in self.per_class_achieved]
        src = ([s / src_total for s in self.per_class_source]
               if self.per_class_source else [float("nan")] * len(self.per_class_achieved))
        return sub, src

    def prior_shift(self) -> list[float]:
        """Relative deviation of each class's share from the source share.

        0.0 means the subset kept the source prior for that class; +0.4 means
        the class is 40% over-represented relative to the full split.
        """
        sub, src = self.class_shares()
        return [(a - b) / b if (np.isfinite(b) and b > 0) else float("nan")
                for a, b in zip(sub, src)]

    def max_prior_shift(self) -> float:
        vals = _finite(np.asarray(self.prior_shift(), dtype=float))
        return float(np.max(np.abs(vals))) if vals.size else float("nan")

    def table(self) -> str:
        shift = self.prior_shift()
        lines = [
            f"== {frac_dir_name(self.fraction)}  seed={self.seed} =="
            f"  {self.n_images}/{self.source_n_images} images"
            f" ({self.n_images / max(self.source_n_images, 1):.1%}),"
            f" {self.n_boxes}/{self.source_n_boxes} boxes",
            f"  {'class':<24}{'target':>9}{'achieved':>10}{'ratio':>8}{'prior Δ':>10}",
        ]
        for i, name in enumerate(self.class_names):
            tgt = self.per_class_target[i]
            got = self.per_class_achieved[i]
            ratio = got / tgt if tgt > 0 else float("nan")
            d = shift[i]
            if tgt > 0 and got == 0:
                flag = "  <-- 0 boxes"
            elif tgt > 0 and ratio < 0.8:
                flag = "  <-- UNDER target (image budget ran out first)"
            elif np.isfinite(d) and abs(d) > 0.15:
                flag = "  <-- class prior shifted"
            else:
                flag = ""
            d_txt = f"{d:+.0%}" if np.isfinite(d) else "n/a"
            lines.append(f"  {name:<24}{tgt:>9.1f}{got:>10}{ratio:>8.2f}{d_txt:>10}{flag}")
        lines.append(
            "  'prior Δ' is this subset's class share minus the source split's, relative. "
            "Quotas are on BOXES but the loop stops on the IMAGE budget, and multi-label images "
            "overshoot common classes, so a small fraction is typically rare-class ENRICHED. "
            "A point on the data-efficiency curve therefore mixes 'less data' with "
            "'different class prior'."
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        shift = self.prior_shift()
        sub_share, src_share = self.class_shares()
        return {
            "fraction": self.fraction,
            "seed": self.seed,
            "dir": None if self.out_dir is None else str(self.out_dir),
            "n_images": self.n_images,
            "n_boxes": self.n_boxes,
            "n_clusters": self.n_clusters,
            "source_n_images": self.source_n_images,
            "source_n_boxes": self.source_n_boxes,
            "class_names": self.class_names,
            "per_class_target": [float(t) for t in self.per_class_target],
            "per_class_achieved": [int(c) for c in self.per_class_achieved],
            "per_class_source": [int(c) for c in self.per_class_source],
            "per_class_share": [float(v) for v in sub_share],
            "source_class_share": [float(v) for v in src_share],
            # the flags a reader needs to see WITHOUT recomputing them
            "per_class_prior_shift": [None if not np.isfinite(v) else float(v) for v in shift],
            "max_prior_shift": (None if not np.isfinite(self.max_prior_shift())
                                else float(self.max_prior_shift())),
            "underfilled_classes": [
                n for i, n in enumerate(self.class_names)
                if self.per_class_target[i] > 0
                and self.per_class_achieved[i] < 0.8 * self.per_class_target[i]
            ],
            "quota_unmet": bool(self.quota_unmet),
            # the exact ids, so a reviewer can audit the split without rerunning
            # the sampler and without trusting that the seed means the same
            # thing on their numpy version
            "image_ids": self.image_ids,
        }


def _build_clusters(
    coco: CocoData, maps: LabelMaps, groups: dict[int, Hashable] | None
) -> list[_Cluster]:
    K = maps.num_classes
    by_key: dict[Hashable, _Cluster] = {}
    for img_id in coco.image_ids:  # sorted -> deterministic cluster order
        key = img_id if groups is None else groups.get(img_id, img_id)
        c = by_key.get(key)
        if c is None:
            c = by_key[key] = _Cluster(key, [], np.zeros(K + 1))
        c.image_ids.append(img_id)
        n_kept = 0
        for ann in coco.anns_by_image.get(img_id, []):
            cid = maps.cat_to_contiguous.get(ann["category_id"])
            if cid is None:  # placeholder category, see coco.py
                continue
            c.counts[cid] += 1
            n_kept += 1
        if n_kept == 0:
            c.counts[K] += 1
    return list(by_key.values())


def select_nested(
    coco: CocoData,
    maps: LabelMaps,
    fractions: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    seed: int = 0,
    groups: dict[int, Hashable] | None = None,
) -> list[SubsetReport]:
    """Class-stratified, nested, seeded subset selection.

    Returns one `SubsetReport` per fraction, ascending, with
    ``image_ids[f_i] ⊆ image_ids[f_i+1]``.

    The loop is "fill the slot that is furthest behind its quota", which makes
    the rarest class the first thing sampled and therefore the thing that
    survives at 10%. Within that slot the cluster is drawn **uniformly at
    random** rather than greedily picking the cluster that closes the most
    deficit at once -- the greedy choice systematically prefers crowded images
    and would shift the boxes-per-image distribution, adding a second
    confound on top of the one the curve is measuring.

    WHAT PROPORTIONAL STRATIFICATION DOES *NOT* GIVE YOU, and it is the
    confound the data-efficiency curve exists to exclude: it does not preserve
    the class prior at small fractions. Two mechanisms, both structural:

      * a slot is skipped once its ratio reaches 1.0. Images are multi-label,
        so common-class quotas saturate early; from then on every remaining
        pick comes from an image carrying a rare class. The 10% subset ends up
        rare-class ENRICHED relative to the full train split.
      * the quotas are counted in BOXES but the loop terminates on the IMAGE
        budget. A rare class can therefore finish well under its target with no
        iteration left to fix it.

    Neither is fixable without giving up something more important (an exact
    per-class box quota would make "10%" mean a different number of images at
    every fraction), so they are MEASURED instead: `SubsetReport.prior_shift()`,
    the `prior Δ` column in `table()`, and `per_class_prior_shift` /
    `underfilled_classes` / `quota_unmet` in `to_dict()` -> `subsets.json`.
    Read them before reading the curve.
    """
    fracs = sorted({float(f) for f in fractions})
    if not fracs or fracs[0] <= 0 or fracs[-1] > 1.0:
        raise ValueError(f"fractions must lie in (0, 1], got {fractions}")

    rng = np.random.default_rng(seed)
    clusters = _build_clusters(coco, maps, groups)
    counts = np.stack([c.counts for c in clusters])           # [C, K+1]
    totals = counts.sum(0)                                    # [K+1]
    n_images_total = len(coco.images)
    names = list(maps.names) + [EMPTY_SLOT]

    selected = np.zeros(len(clusters), dtype=bool)
    achieved = np.zeros_like(totals)
    n_sel_images = 0
    reports: list[SubsetReport] = []

    for f in fracs:
        # The budget is counted in IMAGES, not boxes: "10% of the data" is a
        # labelling-cost question, and labelling cost scales with images.
        budget = max(1, int(round(f * n_images_total)))
        targets = totals * f

        while n_sel_images < budget:
            avail = np.flatnonzero(~selected)
            if avail.size == 0:
                break

            ratio = np.where(totals > 0, achieved / np.maximum(targets, 1e-9), np.inf)
            pool = None
            for slot in np.argsort(ratio):
                if not np.isfinite(ratio[slot]) or ratio[slot] >= 1.0:
                    continue  # quota met, or this slot does not exist at all
                has_slot = avail[counts[avail, slot] > 0]
                if has_slot.size:
                    pool = has_slot
                    break
            if pool is None:
                # every quota met (multi-label images overshoot) -- top the
                # image budget up uniformly so the fraction still means what
                # it says on the axis
                pool = avail

            pick = int(rng.choice(pool))
            selected[pick] = True
            achieved = achieved + counts[pick]
            n_sel_images += clusters[pick].n_images

        image_ids = sorted(i for k in np.flatnonzero(selected) for i in clusters[k].image_ids)
        unmet = bool(np.any((targets > 0) & (achieved < 0.8 * targets)))
        reports.append(
            SubsetReport(
                fraction=f,
                seed=seed,
                image_ids=image_ids,
                class_names=names,
                per_class_target=[float(t) for t in targets],
                per_class_achieved=[int(round(a)) for a in achieved],
                source_n_images=n_images_total,
                source_n_boxes=int(round(totals[:-1].sum())),
                n_clusters=int(selected.sum()),
                per_class_source=[int(round(t)) for t in totals],
                quota_unmet=unmet,
            )
        )

    return reports


# --------------------------------------------------------------------------
# writing the split on disk
# --------------------------------------------------------------------------


def _link_or_copy(src: Path, dst: Path) -> str:
    """Symlink `src` -> `dst`, falling back to a real copy.

    A 4-fraction sweep re-materialises up to 1.85x the train split; on an
    exFAT/network volume, or on Windows without developer mode, symlink() just
    raises and we copy instead. The link is RELATIVE so the whole repo
    (data/ + data/subsets/) can be moved without breaking every subset.
    """
    if dst.is_symlink() or dst.exists():
        return "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(os.path.relpath(src.resolve(), dst.parent.resolve()), dst)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _mirror_split(src_dir: Path, dst_dir: Path) -> str:
    """Reproduce a whole split (valid/test) unchanged.

    Deliberately a directory-level link: the point is that every fraction
    evaluates on the *same bytes*, and a per-file copy invites the thought that
    it could be filtered "just a little" later.
    """
    if dst_dir.is_symlink() or dst_dir.exists():
        return "exists"
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(os.path.relpath(src_dir.resolve(), dst_dir.parent.resolve()), dst_dir,
                   target_is_directory=True)
        return "symlink"
    except OSError:
        shutil.copytree(src_dir, dst_dir)
        return "copy"


def write_subset(
    splits: dict[str, dict[str, Path]],
    report: SubsetReport,
    out_dir: str | Path,
    maps: LabelMaps,
    link: bool = True,
) -> Path:
    """Materialise one fraction as a Roboflow-shaped COCO dataset directory.

        <out_dir>/train/_annotations.coco.json   (filtered)
        <out_dir>/train/*.jpg                    (symlinks into the source)
        <out_dir>/valid/                         (untouched, identical)
        <out_dir>/test/                          (untouched, identical)

    That layout is what `rfdetr` expects as `dataset_dir`, and each split is
    also directly usable as ``CocoDetection(<split>, <split>/_annotations.coco.json)``.

    Order matters here: the label-space guard runs on the filtered annotations
    **before** anything is written, so a fraction that fails it leaves no
    half-built directory behind. `_link_or_copy` and `_mirror_split` both
    early-return on "already exists", so a stale half-built tree from an older
    run would otherwise be silently accepted by the next one -- hence the
    provenance check against `info.cdlab_subset` below.

    WARNING about `<out_dir>/valid` and `<out_dir>/test`: they are symlinks to
    the SOURCE split directories, not copies. That is deliberate (every
    fraction must evaluate on the same bytes), but it means any tool that
    WRITES into `<out_dir>/valid/` writes into the original dataset --
    ultralytics' `labels.cache` is the one that bites. Use the YOLO mirror
    (`write_yolo_subset`, which copies) for anything ultralytics touches.
    """
    out_dir = Path(out_dir)
    src_train_imgs = splits["train"]["images"]
    coco = load_coco(splits["train"]["annotations"])

    keep = set(report.image_ids)
    raw = dict(coco.raw)
    raw["images"] = [im for im in coco.raw["images"] if im["id"] in keep]
    raw["annotations"] = [a for a in coco.raw.get("annotations", []) if a["image_id"] in keep]
    # categories carried over VERBATIM: image ids, annotation ids and
    # category ids all stay in the source space, so predictions.json from a
    # subset run is still comparable to a full run without a remap table.
    provenance = {"fraction": report.fraction, "seed": report.seed,
                  "source": str(splits["train"]["annotations"])}
    raw["info"] = {**raw.get("info", {}), "cdlab_subset": provenance}

    payload = json.dumps(raw)
    train_out = out_dir / "train"
    existing = train_out / "_annotations.coco.json"
    if existing.exists():
        prior = (json.loads(existing.read_text()).get("info") or {}).get("cdlab_subset")
        if prior != provenance:
            raise ValueError(
                f"{out_dir} already holds a DIFFERENT subset ({prior} vs {provenance}). "
                "Image links and the mirrored valid/test symlinks are only ever created when "
                "absent, so writing on top would leave a mix of two runs. Delete the directory "
                "and rebuild."
            )

    # THE guard, run BEFORE anything reaches the disk. If a class lost all of
    # its boxes, build_label_maps drops it, every contiguous id after it shifts
    # by one, and the run silently becomes incomparable to every other point on
    # the curve (and to the YOLO subset, whose class indices come from the same
    # function).
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "_annotations.coco.json"
        probe.write_text(payload)
        sub_maps = build_label_maps(load_coco(probe))
    if sub_maps.names != maps.names:
        raise ValueError(
            f"{frac_dir_name(report.fraction)}: label space changed.\n"
            f"  source: {maps.names}\n"
            f"  subset: {sub_maps.names}\n"
            "A class was sampled down to zero boxes. Raise the fraction, or "
            "merge that class before building subsets.\n"
            "(Nothing was written -- this fraction has no directory on disk.)"
        )

    train_out.mkdir(parents=True, exist_ok=True)
    existing.write_text(payload)

    for im in raw["images"]:
        src = src_train_imgs / im["file_name"]
        if not src.exists():
            continue  # integrity_report() is where missing files get reported
        dst = train_out / im["file_name"]
        if link:
            _link_or_copy(src, dst)
        elif not dst.exists():
            shutil.copy2(src, dst)

    for split in ("valid", "test"):
        if split in splits:
            _mirror_split(splits[split]["images"], out_dir / split)

    report.out_dir = out_dir
    return out_dir


def build_subsets(
    src: str | Path,
    out_root: str | Path,
    fractions: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    seed: int = 0,
    groups: dict[int, Hashable] | None = None,
    link: bool = True,
    yolo_root: str | Path | None = None,
    verbose: bool = True,
) -> list[SubsetReport]:
    """End-to-end: source dataset -> one COCO (and optionally YOLO) dir per fraction."""
    src, out_root = Path(src), Path(out_root)
    splits = find_splits(src)
    if "train" not in splits:
        raise ValueError(f"no train split under {src} (found {sorted(splits)})")
    if "valid" not in splits and verbose:
        print("warning: no valid split found -- the curve has nothing to early-stop on")

    coco = load_coco(splits["train"]["annotations"])
    maps = build_label_maps(coco)
    reports = select_nested(coco, maps, fractions, seed=seed, groups=groups)

    # Two fractions mapping to one directory would have the second silently
    # overwrite the first, and the curve would then plot one dataset twice.
    dirs: dict[str, float] = {}
    for rep in reports:
        name = frac_dir_name(rep.fraction)
        if name in dirs:
            raise ValueError(
                f"fractions {dirs[name]} and {rep.fraction} both map to {name}/ -- "
                "they would overwrite each other. Use fractions that differ by more than "
                "0.0001, or write them to separate roots."
            )
        dirs[name] = rep.fraction

    out_root.mkdir(parents=True, exist_ok=True)
    for rep in reports:
        write_subset(splits, rep, out_root / frac_dir_name(rep.fraction), maps, link=link)
        # The prior shift is a confound on the data-efficiency curve, so it is
        # raised at build time as well as recorded in subsets.json -- nobody
        # reads a json field they were not told to look for.
        shift = rep.max_prior_shift()
        under = rep.to_dict()["underfilled_classes"]
        if np.isfinite(shift) and shift > 0.25:
            warnings.warn(
                f"{frac_dir_name(rep.fraction)}: class prior moved by up to {shift:+.0%} relative "
                "to the source split (multi-label images make common-class quotas saturate early, "
                "so small fractions are rare-class enriched). This point on the data-efficiency "
                "curve mixes 'less data' with 'different class prior'; see the prior Δ column and "
                "per_class_prior_shift in subsets.json.",
                stacklevel=2,
            )
        if under:
            warnings.warn(
                f"{frac_dir_name(rep.fraction)}: {under} finished below 80% of their box quota -- "
                "the sampler stops on the IMAGE budget while quotas are counted in BOXES.",
                stacklevel=2,
            )
        if verbose:
            print(rep.table(), "\n")

    # Nesting is a property people assume rather than check. Check it.
    for a, b in zip(reports, reports[1:]):
        assert set(a.image_ids) <= set(b.image_ids), (
            f"{frac_dir_name(a.fraction)} is not a subset of {frac_dir_name(b.fraction)}"
        )

    manifest = {
        "source": str(src),
        "seed": seed,
        "fractions": [r.fraction for r in reports],
        "class_names": maps.names,
        "clustered": groups is not None,
        "subsets": [r.to_dict() for r in reports],
    }
    (out_root / "subsets.json").write_text(json.dumps(manifest, indent=2))
    if verbose:
        print("wrote", out_root / "subsets.json")

    if yolo_root is not None:
        for rep in reports:
            write_yolo_subset(rep.out_dir, Path(yolo_root) / frac_dir_name(rep.fraction),
                              verbose=verbose)

    return reports


def _coco2yolo_module():
    """Load scripts/coco2yolo.py as a module.

    Imported rather than reimplemented on purpose: that script owns the box
    clamp, the degenerate-box filter and the class ordering, and a second copy
    of those three decisions is exactly how DETR and YOLO end up training on
    subtly different boxes while the README claims they do not. scripts/ is not
    an installed package, hence the path-based load.
    """
    path = Path(__file__).resolve().parent.parent / "scripts" / "coco2yolo.py"
    if not path.exists():
        raise FileNotFoundError(f"expected the converter at {path}")
    spec = importlib.util.spec_from_file_location("_cdlab_coco2yolo", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_yolo_subset(coco_dir: str | Path, yolo_dir: str | Path, verbose: bool = True) -> Path:
    """Emit the YOLO mirror of an already-written COCO subset.

    Note the disk cost: `coco2yolo.convert` copies image bytes (ultralytics
    caches labels next to the images and follows symlinks unevenly across
    versions), so the YOLO tree is real files even though the COCO tree is
    links. That is the deliberate half of the trade -- the COCO side is what
    gets swept over 4 fractions.
    """
    coco_dir, yolo_dir = Path(coco_dir), Path(yolo_dir)
    if verbose:
        print(f"-> YOLO {coco_dir.name}")
    _coco2yolo_module().convert(coco_dir, yolo_dir)
    return yolo_dir


# --------------------------------------------------------------------------
# reading the results back
# --------------------------------------------------------------------------


def collect_results(runs_dir: str | Path, metric: str = "AP50",
                    metrics_file: str = "metrics.json") -> dict[str, dict[float, list[float]]]:
    """Scan ``runs/<model>/frac<NNN>[_seed<k>]/<metrics_file>`` into plot input.

    Returns ``{model: {fraction: [value, ...]}}`` -- a list because several
    seeds at one fraction is the only defensible way to publish this curve
    (BENCHMARK.md §NICE-TO-HAVE). One value per fraction is accepted and simply
    yields single-element lists.
    """
    runs_dir = Path(runs_dir)
    out: dict[str, dict[float, list[float]]] = {}
    for model_dir in sorted(p for p in runs_dir.glob("*") if p.is_dir()):
        for frac_dir in sorted(model_dir.glob("frac*")):
            # frac_from_dir_name is the exact inverse of frac_dir_name, decimals
            # included: reading `frac012p5` back as 0.125 rather than as 12 or 13
            # percent is what keeps the x-axis honest.
            f = frac_from_dir_name(frac_dir.name)
            if f is None:
                continue
            doc_path = frac_dir / metrics_file
            if not doc_path.exists():
                continue
            doc = json.loads(doc_path.read_text())
            value = doc.get("metrics", doc).get(metric)
            if value is None:
                continue
            out.setdefault(model_dir.name, {}).setdefault(f, []).append(float(value))
    return out


# --------------------------------------------------------------------------
# the plot
# --------------------------------------------------------------------------


def _as_fraction(x: float) -> float:
    """Accept 10 or 0.1 for "10%"; percent is what people type.

    The ambiguity is real and cannot be resolved from one number: `1` means
    100%, never 1%. Write 1% as `0.01`. Values in (1, 100] are read as percent,
    values in (0, 1] as fractions.
    """
    x = float(x)
    if x <= 0 or x > 100:
        raise ValueError(f"fraction must lie in (0, 1] or (1, 100] percent, got {x}")
    return x / 100.0 if x > 1.0 else x


def plot_data_efficiency(
    results: dict[str, dict[float, float | Sequence[float]]],
    metric: str = "AP50",
    n_images: dict[float, int] | None = None,
    note: str | None = None,
    prior_shift: dict[float, float] | None = None,
    figsize: tuple[float, float] = (7.2, 4.4),
):
    """AP50 as a function of training-set fraction, log-x, one line per model.

    results : {model_name: {fraction: value}} where value is a float or a
              sequence of per-seed values. With >1 seed the line is the MEDIAN
              and the band is min-max -- not mean +/- sd, which at n=3 invents a
              distribution nobody measured. The seed count is per POINT, not per
              line: a fraction measured once is drawn as a hollow marker and
              carries no band, because labelling the whole line "median of 3
              seeds" when only one of its points has three is a fabrication.
    n_images: optional {fraction: count}, annotates the x axis with the actual
              image counts, because "25%" means nothing to a reader deciding
              whether to buy 500 more labels.
    prior_shift: optional {fraction: max relative class-prior deviation}, from
              `SubsetReport.max_prior_shift()` / `subsets.json`. Annotated on
              the x axis, because a small fraction is typically rare-class
              enriched and that confound is otherwise invisible in this figure.

    Log-x on purpose: label budget is spent multiplicatively (doubling the
    dataset), so a linear axis hides the whole left half, which is the half
    that decides the answer.
    """
    fig, ax = plt.subplots(figsize=figsize)

    for i, (model, series) in enumerate(results.items()):
        pts = sorted((_as_fraction(f), v) for f, v in series.items())
        xs = np.array([f for f, _ in pts], dtype=float)
        vals = [np.atleast_1d(np.asarray(v, dtype=float)) for _, v in pts]
        med = np.array([float(np.median(_finite(v))) for v in vals])
        lo = np.array([float(np.min(_finite(v))) for v in vals])
        hi = np.array([float(np.max(_finite(v))) for v in vals])
        per_point = [int(_finite(v).size) for v in vals]
        counts = sorted(set(per_point))

        c = class_color(i)
        if counts == [1]:
            seed_txt = ""
        elif len(counts) == 1:
            seed_txt = f" (median of {counts[0]} seeds)"
        else:
            seed_txt = f" (median of {min(counts)}-{max(counts)} seeds per point)"
        ax.plot(xs, med, color=c, lw=1.8, label=model + seed_txt)
        multi = np.array([n > 1 for n in per_point])
        # filled = replicated, hollow = a single run with no spread to show
        if multi.any():
            ax.scatter(xs[multi], med[multi], color=c, s=32, zorder=3)
            band = np.where(multi, hi, med)
            band_lo = np.where(multi, lo, med)
            ax.fill_between(xs, band_lo, band, where=multi, color=c, alpha=0.18, lw=0)
        if (~multi).any():
            ax.scatter(xs[~multi], med[~multi], facecolors="none", edgecolors=c,
                       linewidths=1.6, s=36, zorder=3)

    ax.set_xscale("log")
    all_fracs = sorted({_as_fraction(f) for s in results.values() for f in s})
    if all_fracs:
        ax.set_xticks(all_fracs)
        # %g rather than %.0f: 12.5% must not print as 12%.
        labels = [f"{f * 100:g}%" for f in all_fracs]
        if n_images:
            keyed = {_as_fraction(k): v for k, v in n_images.items()}
            labels = [f"{lab}\n{keyed[f]} img" if f in keyed else lab
                      for lab, f in zip(labels, all_fracs)]
        if prior_shift:
            shifted = {_as_fraction(k): v for k, v in prior_shift.items()}
            labels = [f"{lab}\nprior Δ {shifted[f]:+.0%}" if f in shifted else lab
                      for lab, f in zip(labels, all_fracs)]
        ax.set_xticklabels(labels, fontsize=8)
    ax.minorticks_off()  # log minor ticks collide with the explicit fraction ticks

    ax.set_xlabel("training-set fraction (val split held FIXED and complete)")
    ax.set_ylabel(metric)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    if results:  # legend() on an empty axes only emits a UserWarning
        ax.legend(fontsize=8)
    ax.set_title(f"data efficiency: {metric} vs how much data you paid to label")
    # The honest caveats belong on the figure, not in a caption that gets
    # cropped when someone screenshots it: at the smallest fractions a
    # fixed-budget run is measuring convergence as much as data efficiency, and
    # proportional stratification does not hold the class prior fixed there.
    caveats = [
        "Subsets are proportionally stratified but the class prior is NOT preserved at small "
        "fractions (common-class quotas saturate early, so small subsets are rare-class "
        "enriched). Per-class targets, achieved counts and prior shift are in subsets.json.",
        "Hollow marker = a single run at that fraction, no seed spread measured.",
    ]
    if note:
        caveats.insert(0, note)
    fig.text(0.01, -0.02, "\n".join(caveats), fontsize=7, va="top", color="#555555")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Write nested, class-stratified fractional COCO train splits.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("src", type=Path, help="source dataset dir (has train/ valid/ [test/])")
    p.add_argument("out", type=Path, help="output root; one <out>/frac0NN/ per fraction")
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--yolo", type=Path, default=None,
                   help="also write the matching YOLO subsets under this root")
    p.add_argument("--copy", action="store_true",
                   help="copy image files instead of symlinking (slow, 4x disk)")
    p.add_argument("--clusters", type=Path, default=None,
                   help="JSON {image_id: cluster_key} from the leakage audit; "
                        "sample whole near-duplicate clusters instead of images")
    a = p.parse_args(argv)

    groups = None
    if a.clusters is not None:
        groups = {int(k): v for k, v in json.loads(a.clusters.read_text()).items()}

    build_subsets(a.src, a.out, fractions=a.fractions, seed=a.seed, groups=groups,
                  link=not a.copy, yolo_root=a.yolo, verbose=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
