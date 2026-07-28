"""One evaluation harness, used identically by every model in the lab.

Why this file exists: DETR, RF-DETR, YOLO26 and SAM3 all have their own
built-in "val" routines, and their numbers are NOT comparable. They differ in
resize policy, score threshold, max detections, whether crowd boxes count, and
which split they secretly evaluate on. If you compare their self-reported mAP
you are comparing evaluation code, not models.

Protocol enforced here:
  * one ground-truth COCO json, one set of image_ids, for every model
  * predictions are fed in the ORIGINAL image coordinate frame
  * NO score thresholding before evaluation (see `MIN_SCORE`). Thresholding at
    0.5 before mAP is the single most common way people accidentally report a
    30-point deficit -- COCOeval needs the low-confidence tail to trace the
    precision-recall curve.
  * max 100 detections per image, COCO's standard
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

# Keep the tail. 0.001 is what every detection paper uses for the mAP table.
MIN_SCORE = 0.001
MAX_DETS = 100

COCO_METRIC_ORDER = ["AP", "AP50", "AP75", "APs", "APm", "APl",
                     "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


class NoDetections(ValueError):
    """The model produced nothing above `MIN_SCORE` -- a real result, not a bug.

    Its own type so a caller can record "this model detected nothing" without
    also swallowing the `ValueError`s that `loadRes`/`COCOeval` raise on
    malformed result entries. Subclasses `ValueError` so pre-existing
    `except ValueError` callers keep working.
    """


@dataclass
class EvalResult:
    name: str
    metrics: dict[str, float]
    per_class_ap: list[float]          # AP@[.5:.95] per contiguous class id
    per_class_ap50: list[float]
    class_names: list[str]
    _precision: np.ndarray = field(repr=False, default=None)  # [T,R,K,A,M]
    _rec_thrs: np.ndarray = field(repr=False, default=None)
    n_predictions: int = 0

    def pr_curve(self, class_idx: int, iou: float = 0.5):
        """Return (recall, precision) at a given IoU for one class, area=all, maxDet=100."""
        iou_idx = int(round((iou - 0.5) / 0.05))
        p = self._precision[iou_idx, :, class_idx, 0, 2]
        valid = p > -1
        return self._rec_thrs[valid], p[valid]

    def table(self) -> str:
        lines = [f"== {self.name} ({self.n_predictions} raw detections) =="]
        lines.append("  " + "  ".join(f"{m}={self.metrics[m]:.4f}" for m in COCO_METRIC_ORDER[:6]))
        lines.append("  per-class AP50 / AP:")
        for i, n in enumerate(self.class_names):
            lines.append(f"    {n:<24} {self.per_class_ap50[i]:.4f}  {self.per_class_ap[i]:.4f}")
        return "\n".join(lines)


class DetectionAccumulator:
    """Collects predictions from any model into COCO result format.

    Feed it detections in the ORIGINAL image frame. If your model ran on a
    resized image, rescale first -- `scale_boxes` below does it.
    """

    def __init__(self, contiguous_to_cat: dict[int, int]):
        self.contiguous_to_cat = contiguous_to_cat
        self.results: list[dict] = []

    def add(self, image_id: int, boxes_xyxy, scores, labels) -> None:
        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            return
        boxes = _np(boxes_xyxy).reshape(-1, 4)
        scores = _np(scores).reshape(-1)
        labels = _np(labels).reshape(-1).astype(int)

        keep = scores >= MIN_SCORE
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if len(scores) > MAX_DETS:
            top = np.argsort(-scores)[:MAX_DETS]
            boxes, scores, labels = boxes[top], scores[top], labels[top]

        for (x1, y1, x2, y2), s, l in zip(boxes, scores, labels):
            cat = self.contiguous_to_cat.get(int(l))
            if cat is None:
                continue
            self.results.append({
                "image_id": int(image_id),
                "category_id": int(cat),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],  # COCO wants xywh
                "score": float(s),
            })

    def __len__(self) -> int:
        return len(self.results)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.results))
        return path


def _np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def scale_boxes(boxes_xyxy, from_hw: tuple[int, int], to_hw: tuple[int, int]):
    """Map boxes from the network's input frame back to the original image."""
    sy = to_hw[0] / from_hw[0]
    sx = to_hw[1] / from_hw[1]
    b = _np(boxes_xyxy).reshape(-1, 4).copy()
    b[:, [0, 2]] *= sx
    b[:, [1, 3]] *= sy
    return b


def evaluate(
    name: str,
    accumulator: DetectionAccumulator,
    gt_json: str | Path,
    class_names: list[str],
    contiguous_to_cat: dict[int, int],
    verbose: bool = True,
) -> EvalResult:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO(str(gt_json))
        if not accumulator.results:
            raise NoDetections(f"{name}: no detections above MIN_SCORE={MIN_SCORE}")
        dt = gt.loadRes(list(accumulator.results))
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.params.maxDets = [1, 10, MAX_DETS]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    metrics = {k: float(v) for k, v in zip(COCO_METRIC_ORDER, ev.stats)}

    # precision: [iou_thr(10), recall_thr(101), class, area(4), maxdet(3)]
    prec = ev.eval["precision"]
    cat_ids = list(ev.params.catIds)
    per_class_ap, per_class_ap50 = [], []
    for i in range(len(class_names)):
        cat = contiguous_to_cat[i]
        if cat not in cat_ids:
            per_class_ap.append(float("nan"))
            per_class_ap50.append(float("nan"))
            continue
        k = cat_ids.index(cat)
        p_all = prec[:, :, k, 0, 2]
        p_50 = prec[0, :, k, 0, 2]
        per_class_ap.append(float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else float("nan"))
        per_class_ap50.append(float(np.mean(p_50[p_50 > -1])) if (p_50 > -1).any() else float("nan"))

    # reindex the precision tensor into our contiguous class order for PR curves
    reordered = np.full((prec.shape[0], prec.shape[1], len(class_names), prec.shape[3], prec.shape[4]), -1.0)
    for i in range(len(class_names)):
        cat = contiguous_to_cat[i]
        if cat in cat_ids:
            reordered[:, :, i] = prec[:, :, cat_ids.index(cat)]

    res = EvalResult(
        name=name,
        metrics=metrics,
        per_class_ap=per_class_ap,
        per_class_ap50=per_class_ap50,
        class_names=class_names,
        _precision=reordered,
        _rec_thrs=np.array(ev.params.recThrs),
        n_predictions=len(accumulator),
    )
    if verbose:
        print(res.table())
    return res


# --------------------------------------------------------------------------
# error analysis
# --------------------------------------------------------------------------


def box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [N,4], b [M,4] xyxy -> [N,M]"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def classify_errors(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels,
                    score_thr: float = 0.5, iou_fg: float = 0.5, iou_bg: float = 0.1) -> dict:
    """TIDE-style breakdown for one image. Tells you WHICH kind of wrong.

    tp   : IoU >= iou_fg, correct class, and the first (highest-scoring)
           detection to claim that ground-truth box
    dupe : IoU >= iou_fg, correct class, but a higher-scoring detection already
           claimed that box. This is the axis on which "NMS-free" claims live or
           die -- DETR and YOLO26 both assert they suppress duplicates
           architecturally, and this counts whether they actually do.
    cls  : IoU >= iou_fg with some box, wrong class
    loc  : iou_bg <= IoU < iou_fg against a same-class box -- found it, sloppy box
    bkg  : matches nothing (IoU < iou_bg everywhere), i.e. hallucination
    miss : a ground-truth box that no detection claimed OR explained

    Definitional choices, stated because TIDE's paper leaves them implicit and
    they change the numbers:

    * Detections are processed in **descending score order**. Without this,
      which detection claims a box depends on list order, and `tp` vs `dupe`
      becomes arbitrary.
    * A ground-truth box is claimed **at most once**. The previous version let
      every overlapping detection score a `tp`, which inflated `tp`, hid the
      duplicate rate entirely, and made `miss` too small.
    * A `cls` or `loc` error **explains** a ground-truth box (so it is not also
      counted as `miss` -- the model did find the damage) but does **not claim**
      it (so a later correct-class detection can still register a `tp`).
    """
    pb, pl, ps = _np(pred_boxes).reshape(-1, 4), _np(pred_labels).reshape(-1), _np(pred_scores).reshape(-1)
    keep = ps >= score_thr
    pb, pl, ps = pb[keep], pl[keep], ps[keep]
    gb, gl = _np(gt_boxes).reshape(-1, 4), _np(gt_labels).reshape(-1)

    out = {"tp": 0, "dupe": 0, "cls": 0, "loc": 0, "bkg": 0, "miss": 0}
    if len(gb) == 0:
        out["bkg"] = len(pb)
        return out
    if len(pb) == 0:
        out["miss"] = len(gb)
        return out

    order = np.argsort(-ps)          # highest confidence gets first claim
    pb, pl = pb[order], pl[order]
    iou = box_iou_np(pb, gb)

    claimed: set[int] = set()        # a correct-class detection took this GT
    explained: set[int] = set()      # something covered it, right or wrong class

    for i in range(len(pb)):
        same_class = gl == pl[i]
        # best same-class GT, and best GT of any class -- they can differ
        iou_same = np.where(same_class, iou[i], -1.0)
        j_same = int(np.argmax(iou_same))
        best_same = iou_same[j_same]
        j_any = int(np.argmax(iou[i]))
        best_any = iou[i, j_any]

        if best_same >= iou_fg:
            if j_same in claimed:
                out["dupe"] += 1
            else:
                out["tp"] += 1
                claimed.add(j_same)
            explained.add(j_same)
        elif best_any >= iou_fg:
            out["cls"] += 1
            explained.add(j_any)
        elif best_same >= iou_bg:
            out["loc"] += 1
            explained.add(j_same)
        else:
            out["bkg"] += 1

    out["miss"] = len(gb) - len(claimed | explained)
    return out


# --------------------------------------------------------------------------
# latency
# --------------------------------------------------------------------------


def benchmark_latency(fn, sample, device, n: int = 50, warmup: int = 10) -> dict:
    """Median wall-clock ms per call, with the synchronisation people forget.

    Without sync you are timing how fast Python can queue kernels, which on a
    5080 will happily report 0.3 ms for a model that takes 25 ms.
    """
    from .device import sync

    for _ in range(warmup):
        fn(sample)
    sync(device)

    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(sample)
        sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {
        "median_ms": float(np.median(t)),
        "p90_ms": float(np.percentile(t, 90)),
        "mean_ms": float(t.mean()),
        "fps": float(1000 / np.median(t)),
        "n": n,
    }


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_m": total / 1e6, "trainable_m": trainable / 1e6}


def save_result(res: EvalResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "name": res.name,
        "metrics": res.metrics,
        "per_class_ap": res.per_class_ap,
        "per_class_ap50": res.per_class_ap50,
        "class_names": res.class_names,
        "n_predictions": res.n_predictions,
    }, indent=2))
    return path
