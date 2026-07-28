"""Confidence, thresholds, and whether a 0.7 means 70%.

Why this file exists: mAP is an integral over every operating point, so it
answers "is this model good?" and refuses to answer "where do I set the
threshold, and what do I get there?". For a claims pipeline that auto-approves
above some confidence, the second question is the only one that pays. This
module turns a `predictions.json` into the two artifacts that answer it:

  * a threshold sweep -- precision / recall / F-beta as a function of tau, plus
    the tau you would actually pick under a stated rule
  * a reliability diagram -- of the detections that scored ~0.7, what fraction
    were correct?

WHY DETECTION CALIBRATION IS NOT CLASSIFICATION CALIBRATION
-----------------------------------------------------------
Classification calibration has a fixed denominator. N images in, N predictions
out, each with exactly one right answer; a confidence bin's "accuracy" is
well-defined because membership of the bin is not something the model chooses.

Detection has none of that:

1. **No fixed denominator.** The model decides how many boxes to emit. A
   detector that emits 300 queries per image and one that emits 12 after NMS
   populate the bins completely differently, so bin counts -- and therefore the
   count-weighted ECE -- are partly a decoding policy, not a property of the
   probabilities. Background predictions are unbounded: nothing stops a model
   from producing a million low-confidence boxes, each of which would be a
   fresh negative.

2. **The tail dominates.** We evaluate down to `MIN_SCORE=0.001` because
   COCOeval needs the tail to trace the PR curve. That tail is mostly junk, so
   uniform-width bins put ~99% of the mass in bin 0 and the reported ECE
   becomes a statement about the junk. Hence `strategy="quantile"` is the
   default here: equal-mass bins, so every bin is estimable.

3. **"Correct" is a threshold, not a fact.** A detection is a true positive
   only relative to an IoU cut and a matching rule. The same prediction set is
   better or worse calibrated at IoU 0.5 than at 0.75. Confidence is really a
   joint claim -- object exists AND box is tight enough AND class is right --
   collapsed into one scalar, so miscalibration cannot be attributed without
   the error decomposition beside it.

4. **Misses are invisible.** A false negative never enters a bin, because
   there is no prediction to bin. ECE is completely blind to recall: a model
   that finds one scratch out of fifty and is honest about the one scores a
   perfect ECE. Never publish ECE without the sweep next to it.

5. **Duplicates punish honesty.** A second, correct-looking box on an
   already-matched object is a false positive, so a detector that localises
   perfectly but fires twice looks systematically overconfident. That is the
   right accounting for a deployment (a human sees two claims for one dent),
   but it is not what "overconfident" means in a classifier.

6. **Score scales are not comparable across models.** DETR is softmax over
   classes with a no-object slot; RF-DETR and YOLO train with sigmoid focal
   loss, which drags scores down for everybody. **Thresholds do not transfer
   between models. The precision and recall achieved at them do.** Compare the
   sweeps, never the taus -- `plot_threshold_sweep_multi` is drawn so that the
   curves, not the argmaxes, are what the eye lands on.

Everything here is computed offline from a saved `predictions.json` plus the GT
`CocoData` -- no model, no GPU. Matching is deliberately NOT read out of
COCOeval's accumulated tensors: `cocoeval.py` monotonises precision into an
envelope before sampling it onto the recall grid, while the score it reports at
the same index is the raw one, so the (score, precision, recall) triple you can
read out of `eval["precision"]` / `eval["scores"]` is internally inconsistent
and optimistic. If the pitch is "this is what you would ship", the number has
to come from counting.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluate import MAX_DETS, MIN_SCORE, box_iou_np
from .viz import _finite, class_color

# Bins holding fewer than this are excluded from MCE. A bin with 3 detections
# can report a gap of 1.0 by chance; the maximum over noisy bins is a maximum
# over noise. They still count towards ECE, which is mass-weighted and so
# already discounts them.
MIN_BIN_COUNT = 10


# --------------------------------------------------------------------------
# matching
# --------------------------------------------------------------------------


@dataclass
class MatchedDetections:
    """Every prediction, sorted by descending score, tagged TP or FP.

    This is the only structure the rest of the module needs: a sweep is a
    cumulative sum over `is_tp`, and a reliability diagram is a binned mean of
    it. `n_gt` is carried separately because false negatives are not rows here
    -- they are the part of the denominator that never got predicted.
    """

    scores: np.ndarray            # [N] descending
    is_tp: np.ndarray             # [N] bool
    labels: np.ndarray            # [N] contiguous class id
    image_ids: np.ndarray         # [N]
    n_gt: int                     # GT boxes counted (crowd excluded if ignored)
    n_gt_per_class: dict[int, int]
    class_names: list[str]
    n_images: int
    iou_thr: float
    name: str = ""
    n_ignored: int = field(default=0, repr=False)   # matched a crowd region
    # Two DIFFERENT conditions, kept apart on purpose. "outside the requested
    # image_ids" is benign whenever the caller asked for a subset; "unknown
    # category_id" is almost always a broken label map. Merging them into one
    # counter makes a data bug indistinguishable from a deliberate slice.
    n_outside_image_ids: int = field(default=0, repr=False)
    n_unknown_category: int = field(default=0, repr=False)
    # Rows the caller's own maxDets policy removed (see `match_predictions`).
    n_truncated: int = field(default=0, repr=False)

    def __len__(self) -> int:
        return int(self.scores.size)

    @property
    def n_unmatched_input(self) -> int:
        """Total input rows dropped. Read the two components, not this."""
        return int(self.n_outside_image_ids + self.n_unknown_category)

    def for_class(self, class_idx: int) -> MatchedDetections:
        """Slice to one class, keeping that class's GT count as the denominator."""
        m = self.labels == class_idx
        return MatchedDetections(
            scores=self.scores[m],
            is_tp=self.is_tp[m],
            labels=self.labels[m],
            image_ids=self.image_ids[m],
            n_gt=self.n_gt_per_class.get(class_idx, 0),
            n_gt_per_class={class_idx: self.n_gt_per_class.get(class_idx, 0)},
            class_names=self.class_names,
            n_images=self.n_images,
            iou_thr=self.iou_thr,
            name=f"{self.name}/{self.class_names[class_idx]}" if self.name else self.class_names[class_idx],
        )

    def summary(self) -> str:
        tp = int(self.is_tp.sum())
        # A model can legitimately produce nothing -- an empty `for_class` slice,
        # or a detector that fired on nothing at all. `.min()` on a zero-size
        # array raises, and a summary that crashes is the least useful possible
        # reaction to "the model found nothing".
        span = (
            f"  score range {self.scores.min():.4f} .. {self.scores.max():.4f}"
            if len(self) else "  score range n/a -- no detections"
        )
        return (
            f"== {self.name or 'matched'} @ IoU {self.iou_thr} ==\n"
            f"  {len(self)} detections over {self.n_images} images, "
            f"{tp} TP / {len(self) - tp} FP, {self.n_gt} GT boxes\n"
            f"  recall ceiling (all detections kept) = {tp / max(self.n_gt, 1):.4f}\n"
            + span
            + (f"\n  {self.n_ignored} detections ignored (crowd region)" if self.n_ignored else "")
            + (f"\n  {self.n_outside_image_ids} input rows for images outside the requested "
               "image_ids (expected if you passed a subset)"
               if self.n_outside_image_ids else "")
            + (f"\n  {self.n_unknown_category} input rows with a category_id absent from the "
               "label map -- CHECK THE LABEL MAP, this is usually a bug"
               if self.n_unknown_category else "")
            + (f"\n  {self.n_truncated} input rows dropped by the per-(image, category) "
               "maxDets cap" if self.n_truncated else "")
        )


def match_predictions(
    results,
    gt,
    maps,
    iou_thr: float = 0.5,
    name: str = "",
    image_ids=None,
    ignore_crowd: bool = True,
    max_dets: int | None = MAX_DETS,
) -> MatchedDetections:
    """Tag every prediction TP/FP against GT. Returns (score, is_tp) pairs.

    `results` is the COCO result format `DetectionAccumulator` produces -- pass
    the accumulator itself, the list of dicts, or a path to `predictions.json`.
    `gt` is a `cdlab.coco.CocoData`; `maps` is a `cdlab.coco.LabelMaps` (only
    `.cat_to_contiguous` and `.names` are used).

    MATCHING RULE, and why this one:

      Sort predictions by descending score. Walk them in that order; a
      prediction claims the highest-IoU *unclaimed* GT box **of its own class**
      with IoU >= `iou_thr`. Claimed GT is consumed -- a second prediction on
      the same object is a false positive, never a second TP.

    Three choices worth defending:

    * **Greedy by score, not Hungarian.** Optimal one-to-one assignment would
      score every model slightly higher, but COCOeval is greedy-by-score and
      the whole point of this repo is that one protocol is used everywhere.
      Greedy also has a property the sweep depends on: because higher-scoring
      predictions match first, deleting the low-score tail can never change the
      TP/FP verdict of a surviving prediction. That is what makes it valid to
      match once at `MIN_SCORE` and then threshold afterwards, instead of
      re-matching at every tau.

    * **One GT per prediction, GT consumed.** Duplicate suppression is a real
      difference between an NMS-free DETR and an NMS'd YOLO, and this repo
      exists partly to measure it. Letting duplicates count as TPs would reward
      spraying boxes.

    * **Same class only.** A dent box drawn perfectly around a scratch is a
      false positive *and* leaves the scratch a miss. The alternative
      (class-agnostic matching) silently forgives every confusion and is why
      `evaluate.classify_errors` under-reports misses.

    Matching is per-image and therefore independent across images, so the
    within-image descending walk is identical to a global descending walk.
    Score ties are broken by input order (stable sort), so the result is
    deterministic.

    `ignore_crowd`: `iscrowd=1` GT is excluded from the recall denominator, and
    a prediction that overlaps a crowd region by >= `iou_thr` is dropped rather
    than charged as a false positive. This approximates COCOeval's ignore
    semantics; COCOeval uses intersection-over-detection-area for crowds, we
    use plain IoU, which is stricter. The lab's dataset reports its crowd count
    in `coco.integrity_report` -- it is normally zero, and then this branch is
    dead code.

    HOW FAR THE "SAME PROTOCOL AS COCOeval" CLAIM ACTUALLY GOES:

    * The greedy same-class descending walk with GT consumption reproduces
      `cocoeval.evaluateImg` **only for `area='all'`, `maxDets=100`, and a
      single IoU threshold**. COCOeval's headline AP averages over ten IoU
      thresholds and reports four area ranges; none of that is reproduced here,
      and nothing in this module should be compared against an `AP` (as opposed
      to an `AP50`) number.
    * `max_dets` applies COCOeval's truncation policy: the top-`max_dets`
      detections **per (image, category)** (`cocoeval.py`'s
      `dt[0:maxDet]` inside the per-category loop). Pass `None` to disable it.
      Note this is a *different* policy from `DetectionAccumulator`, which caps
      100 per image in TOTAL, across all categories -- strictly stricter. If
      your rows came from the accumulator the cap here is never binding; if you
      hand-built the list, it is what keeps this function comparable to
      `evaluate()`. The count removed is reported as `n_truncated`.
    * The crowd difference (IoU rather than intersection-over-detection-area)
      is described above.
    """
    rows = _as_results(results)
    ids = list(gt.image_ids) if image_ids is None else [int(i) for i in image_ids]
    keep_ids = set(ids)

    by_image: dict[int, list[tuple]] = defaultdict(list)
    n_outside = n_unknown_cat = 0
    for r in rows:
        img_id = int(r["image_id"])
        cls = maps.cat_to_contiguous.get(int(r["category_id"]))
        if img_id not in keep_ids:
            n_outside += 1
            continue
        if cls is None:
            n_unknown_cat += 1
            continue
        x, y, w, h = r["bbox"]                      # COCO stores xywh
        by_image[img_id].append((float(r["score"]), int(cls), float(x), float(y),
                                 float(x + w), float(y + h)))

    # COCOeval's maxDets cap, per (image, category), applied before matching.
    # Greedy-by-score means removing the low-score tail cannot change a
    # surviving detection's verdict, so this is a pure truncation.
    n_truncated = 0
    if max_dets is not None:
        for img_id, preds in by_image.items():
            by_cat: dict[int, list[tuple]] = defaultdict(list)
            for row in preds:
                by_cat[int(row[1])].append(row)
            if all(len(v) <= max_dets for v in by_cat.values()):
                continue
            kept: list[tuple] = []
            for rows_c in by_cat.values():
                order_c = sorted(range(len(rows_c)), key=lambda k: -rows_c[k][0])
                kept.extend(rows_c[k] for k in order_c[:max_dets])
                n_truncated += max(len(rows_c) - max_dets, 0)
            by_image[img_id] = kept

    all_scores, all_tp, all_labels, all_imgs = [], [], [], []
    n_gt_per_class: dict[int, int] = {i: 0 for i in range(len(maps.names))}
    n_gt = n_ignored = 0

    for img_id in ids:
        anns = gt.anns_by_image.get(img_id, [])
        gb, gl, cb, cl = [], [], [], []
        for a in anns:
            cls = maps.cat_to_contiguous.get(int(a["category_id"]))
            if cls is None:
                continue
            x, y, w, h = a["bbox"]
            box = [float(x), float(y), float(x + w), float(y + h)]
            if ignore_crowd and a.get("iscrowd", 0):
                cb.append(box)
                cl.append(cls)
            else:
                gb.append(box)
                gl.append(cls)
        gb = np.asarray(gb, dtype=float).reshape(-1, 4)
        gl = np.asarray(gl, dtype=int)
        cb = np.asarray(cb, dtype=float).reshape(-1, 4)
        cl = np.asarray(cl, dtype=int)

        n_gt += len(gb)
        for c in gl:
            n_gt_per_class[int(c)] += 1

        preds = by_image.get(img_id, [])
        if not preds:
            continue
        p = np.asarray(preds, dtype=float)
        order = np.argsort(-p[:, 0], kind="stable")
        p = p[order]
        ps, pl, pb = p[:, 0], p[:, 1].astype(int), p[:, 2:6]   # score, class, xyxy

        iou = box_iou_np(pb, gb) if len(gb) else np.zeros((len(pb), 0))
        crowd_iou = box_iou_np(pb, cb) if len(cb) else np.zeros((len(pb), 0))
        claimed = np.zeros(len(gb), dtype=bool)

        for i in range(len(pb)):
            tp = False
            if len(gb):
                # same class, not yet claimed, IoU over the bar
                cand = (~claimed) & (gl == pl[i]) & (iou[i] >= iou_thr)
                if cand.any():
                    j = int(np.flatnonzero(cand)[np.argmax(iou[i][cand])])
                    claimed[j] = True
                    tp = True
            if not tp and len(cb):
                same = cl == pl[i]
                if same.any() and crowd_iou[i][same].max() >= iou_thr:
                    n_ignored += 1
                    continue
            all_scores.append(ps[i])
            all_tp.append(tp)
            all_labels.append(int(pl[i]))
            all_imgs.append(img_id)

    scores = np.asarray(all_scores, dtype=float)
    order = np.argsort(-scores, kind="stable")      # stable: ties keep input order
    return MatchedDetections(
        scores=scores[order],
        is_tp=np.asarray(all_tp, dtype=bool)[order],
        labels=np.asarray(all_labels, dtype=int)[order],
        image_ids=np.asarray(all_imgs, dtype=int)[order],
        n_gt=n_gt,
        n_gt_per_class=n_gt_per_class,
        class_names=list(maps.names),
        n_images=len(ids),
        iou_thr=iou_thr,
        name=name,
        n_ignored=n_ignored,
        n_outside_image_ids=n_outside,
        n_unknown_category=n_unknown_cat,
        n_truncated=n_truncated,
    )


def _as_results(obj) -> list[dict]:
    """Accept a DetectionAccumulator, a list of COCO result dicts, or a path."""
    if hasattr(obj, "results"):
        return list(obj.results)
    if isinstance(obj, (str, Path)):
        return list(json.loads(Path(obj).read_text()))
    return list(obj)


# --------------------------------------------------------------------------
# threshold sweep
# --------------------------------------------------------------------------


MICRO_CAVEAT = (
    "MICRO-averaged over classes (tp/fp pooled, recall over the pooled GT count): "
    "the majority class dominates every number here. The repo's headline mAP is a "
    "MACRO average -- these two answer different questions and must not be compared. "
    "Use sweep_per_class() for the per-class picture."
)


@dataclass
class SweepResult:
    """Precision / recall / F-beta as a function of the confidence threshold.

    Class-pooled (micro). See `MICRO_CAVEAT` and `threshold_sweep`.
    """

    name: str
    thresholds: np.ndarray        # ascending
    precision: np.ndarray
    recall: np.ndarray
    f_beta: np.ndarray
    n_pred: np.ndarray            # detections kept at each tau
    tp: np.ndarray
    fp: np.ndarray
    fp_per_image: np.ndarray
    n_gt: int
    n_images: int
    beta: float
    iou_thr: float
    best_threshold: float
    best_f: float
    best_precision: float
    best_recall: float
    min_precision: float | None = None
    target_threshold: float | None = None      # tau meeting min_precision
    target_precision: float | None = None
    target_recall: float | None = None

    def summary(self) -> str:
        lines = [
            f"== {self.name or 'sweep'} @ IoU {self.iou_thr}, beta={self.beta} ==",
            f"  F{self.beta:g}-optimal  tau={self.best_threshold:.4f}  "
            f"P={self.best_precision:.4f} R={self.best_recall:.4f} F={self.best_f:.4f}",
        ]
        if self.min_precision is not None:
            if self.target_threshold is None:
                lines.append(
                    f"  precision >= {self.min_precision:.2f} is UNREACHABLE -- "
                    f"max precision on this sweep is {np.nanmax(self.precision):.4f}"
                )
            else:
                lines.append(
                    f"  P >= {self.min_precision:.2f}   tau={self.target_threshold:.4f}  "
                    f"P={self.target_precision:.4f} R={self.target_recall:.4f}"
                )
        lines.append(f"  {self.n_gt} GT boxes over {self.n_images} images "
                     f"({self.n_gt / max(self.n_images, 1):.2f} GT/image)")
        lines.append("  " + MICRO_CAVEAT)
        return "\n".join(lines)

    def as_dict(self) -> dict:
        """JSON-safe, for whatever writes runs/<model>/*.json."""
        return {
            "name": self.name,
            "averaging": "micro",
            "averaging_note": MICRO_CAVEAT,
            "iou_thr": self.iou_thr,
            "beta": self.beta,
            "n_gt": self.n_gt,
            "n_images": self.n_images,
            "best": {"threshold": self.best_threshold, "f_beta": self.best_f,
                     "precision": self.best_precision, "recall": self.best_recall},
            "min_precision": self.min_precision,
            "target": {"threshold": self.target_threshold,
                       "precision": self.target_precision,
                       "recall": self.target_recall},
            "curve": {
                "thresholds": self.thresholds.tolist(),
                "precision": self.precision.tolist(),
                "recall": self.recall.tolist(),
                "f_beta": self.f_beta.tolist(),
                "fp_per_image": self.fp_per_image.tolist(),
            },
        }


def threshold_sweep(
    matched: MatchedDetections,
    beta: float = 1.0,
    n_thresholds: int = 200,
    min_precision: float | None = None,
    thresholds=None,
) -> SweepResult:
    """Sweep tau, return the curve plus two operating points.

    **This sweep is MICRO-averaged.** `tp` and `fp` are pooled across every
    class and recall divides by the pooled `matched.n_gt`, so on an imbalanced
    dataset -- which this one badly is -- precision, recall, F-beta and the
    recommended tau are essentially properties of the majority class. COCO mAP,
    the repo's headline metric, is a MACRO average over classes. The two
    numbers are not comparable and a reader will try to compare them anyway, so
    say which one you are quoting. `sweep_per_class` gives the macro view (and
    returns None for classes too thin to support a threshold choice).

    `beta` weights recall against precision: F1 (beta=1) says a missed dent and
    a phantom dent cost the same, which for a claims pipeline they do not.
    State the beta you use and why; do not select on F1 while arguing the costs
    are asymmetric.

    `min_precision` asks the question an insurer actually asks -- "I will not
    auto-approve below 90% precision, how much recall does that buy me?". The
    returned `target_threshold` is the tau with the **highest recall** among
    those whose precision clears the bar, not the tau with the highest
    precision. Precision is not monotone in tau (it wobbles wherever a lone
    high-scoring FP sits), so "the first tau that clears the bar" is a noisier
    answer than the best one.

    Selecting tau here and reporting its precision here is the most overfit
    number available. Sweep on valid, then feed the frozen tau to
    `operating_point()` on test.
    """
    if len(matched) == 0:
        raise ValueError(f"{matched.name or 'matched'}: no detections to sweep")

    s = matched.scores                                # descending
    if thresholds is None:
        # Grid over the score distribution's own quantiles, not over [0,1]:
        # detections pile up near MIN_SCORE, and a uniform grid spends 195 of
        # its 200 points in a region where nothing changes.
        idx = np.unique(np.linspace(0, len(s) - 1, n_thresholds).round().astype(int))
        thr = np.unique(s[idx])
    else:
        thr = np.unique(np.asarray(thresholds, dtype=float))

    asc = s[::-1]
    kept = len(s) - np.searchsorted(asc, thr, side="left")   # count of score >= tau
    tp_cum = np.cumsum(matched.is_tp)
    tp = np.where(kept > 0, tp_cum[np.clip(kept - 1, 0, None)], 0).astype(float)
    fp = kept - tp

    # No detections kept -> precision is vacuous. 1.0 keeps the curve drawable
    # and costs nothing, because recall (and therefore F) is 0 there anyway.
    precision = np.where(kept > 0, tp / np.maximum(kept, 1), 1.0)
    recall = tp / max(matched.n_gt, 1)
    b2 = beta ** 2
    denom = b2 * precision + recall
    f_beta = np.where(denom > 0, (1 + b2) * precision * recall / np.maximum(denom, 1e-12), 0.0)

    best = int(np.argmax(f_beta))
    target_thr = target_p = target_r = None
    if min_precision is not None:
        ok = (precision >= min_precision) & (kept > 0)
        if ok.any():
            # highest recall among qualifying taus; ties -> the higher precision
            cand = np.flatnonzero(ok)
            j = cand[np.lexsort((precision[cand], recall[cand]))[-1]]
            target_thr = float(thr[j])
            target_p = float(precision[j])
            target_r = float(recall[j])

    return SweepResult(
        name=matched.name,
        thresholds=thr,
        precision=precision,
        recall=recall,
        f_beta=f_beta,
        n_pred=kept.astype(int),
        tp=tp.astype(int),
        fp=fp.astype(int),
        fp_per_image=fp / max(matched.n_images, 1),
        n_gt=matched.n_gt,
        n_images=matched.n_images,
        beta=float(beta),
        iou_thr=matched.iou_thr,
        best_threshold=float(thr[best]),
        best_f=float(f_beta[best]),
        best_precision=float(precision[best]),
        best_recall=float(recall[best]),
        min_precision=min_precision,
        target_threshold=target_thr,
        target_precision=target_p,
        target_recall=target_r,
    )


def operating_point(matched: MatchedDetections, threshold: float, beta: float = 1.0) -> dict:
    """What a single, already-chosen tau achieves. Use this to apply a
    threshold selected on valid to the test split, which is the only honest
    way to quote a deployment precision."""
    keep = matched.scores >= threshold
    tp = int(matched.is_tp[keep].sum())
    n = int(keep.sum())
    fp = n - tp
    p = tp / n if n else 1.0
    r = tp / max(matched.n_gt, 1)
    b2 = beta ** 2
    f = (1 + b2) * p * r / (b2 * p + r) if (b2 * p + r) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": float(p),
        "recall": float(r),
        "f_beta": float(f),
        "beta": float(beta),
        "tp": tp, "fp": fp, "fn": int(matched.n_gt - tp),
        "n_pred": n,
        "fp_per_image": fp / max(matched.n_images, 1),
        "iou_thr": matched.iou_thr,
    }


def sweep_per_class(
    matched: MatchedDetections,
    beta: float = 1.0,
    min_precision: float | None = None,
    min_support: int = 25,
    n_thresholds: int = 200,
) -> dict[str, SweepResult | None]:
    """One sweep per class. Classes with fewer than `min_support` GT boxes get
    `None`, not a number -- a tau selected off 8 positives is noise wearing four
    decimal places, and printing it invites the reader to trust it."""
    out: dict[str, SweepResult | None] = {}
    for i, cname in enumerate(matched.class_names):
        sub = matched.for_class(i)
        if sub.n_gt < min_support or len(sub) == 0:
            out[cname] = None
            continue
        out[cname] = threshold_sweep(sub, beta=beta, n_thresholds=n_thresholds,
                                     min_precision=min_precision)
    return out


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------


@dataclass
class CalibrationResult:
    """Binned empirical accuracy against confidence, plus ECE / MCE / Brier."""

    name: str
    bin_edges: np.ndarray
    bin_count: np.ndarray
    bin_confidence: np.ndarray    # mean score in the bin (nan if empty)
    bin_accuracy: np.ndarray      # fraction TP in the bin (nan if empty)
    ece: float
    mce: float
    brier: float
    n: int
    strategy: str
    min_score: float
    iou_thr: float
    min_bin_count: int = MIN_BIN_COUNT
    # ECE is bin-count sensitive, and with `strategy="quantile"` the achieved
    # bin count is data-dependent: repeated scores collapse quantiles, so
    # `np.unique` can return far fewer edges than requested. Two models binned
    # "the same way" can therefore be binned differently in fact. Record both.
    n_bins_requested: int = 0
    n_bins_achieved: int = 0

    @property
    def bins_collapsed(self) -> bool:
        return self.n_bins_achieved < self.n_bins_requested

    def summary(self) -> str:
        bins = f"{self.n_bins_achieved} {self.strategy} bins"
        if self.bins_collapsed:
            bins += f" ({self.n_bins_requested} requested -- repeated scores collapsed the quantiles)"
        lines = [
            f"== {self.name or 'calibration'} @ IoU {self.iou_thr} "
            f"({self.n} detections, score >= {self.min_score:g}, {bins}) ==",
            f"  ECE={self.ece:.4f}  MCE={self.mce:.4f} (bins with >= {self.min_bin_count})  "
            f"Brier={self.brier:.4f}",
            "  ECE is comparable across models only on a COMMON partition; these edges "
            "are this model's own.",
            "  conf -> acc  (n)",
        ]
        for c, a, n in zip(self.bin_confidence, self.bin_accuracy, self.bin_count):
            if n == 0:
                continue
            lines.append(f"    {c:.3f} -> {a:.3f}  ({int(n)})")
        lines.append("  ECE is blind to false negatives; read it beside the sweep.")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "name": self.name, "ece": self.ece, "mce": self.mce, "brier": self.brier,
            "n": self.n, "strategy": self.strategy, "min_score": self.min_score,
            "iou_thr": self.iou_thr, "min_bin_count": self.min_bin_count,
            "n_bins_requested": self.n_bins_requested,
            "n_bins_achieved": self.n_bins_achieved,
            "bin_edges": self.bin_edges.tolist(),
            "bin_count": self.bin_count.astype(int).tolist(),
            "bin_confidence": _json_floats(self.bin_confidence),
            "bin_accuracy": _json_floats(self.bin_accuracy),
        }


def reliability_diagram(
    matched: MatchedDetections,
    n_bins: int = 15,
    strategy: str = "quantile",
    min_score: float = MIN_SCORE,
    min_bin_count: int = MIN_BIN_COUNT,
    name: str | None = None,
) -> CalibrationResult:
    """Bin detections by confidence and measure what fraction were right.

    `strategy`:
      * ``"quantile"`` (default) -- equal-mass bins. Detection scores are
        wildly non-uniform (most of the mass sits just above `MIN_SCORE`), so
        uniform bins leave 13 of 15 bins with single-digit counts and the
        diagram becomes unreadable noise above 0.5.
      * ``"uniform"`` -- equal-width bins on [0, 1]. This is the textbook
        figure and the one to use when comparing against published ECE
        numbers, which are almost always computed this way.

    `n_bins` is a REQUEST, not a guarantee, under ``"quantile"``: repeated
    scores make quantiles coincide and `np.unique` drops the duplicates, so the
    achieved bin count can be much smaller. ECE is bin-count sensitive, so the
    result records `n_bins_requested` and `n_bins_achieved` and `summary()`
    prints both. Two models compared on their own quantile edges are compared
    on two different partitions -- use ``strategy="uniform"`` (or pass explicit
    edges upstream) if the ECEs are going side by side in a table.

    `min_score` filters the evaluation tail. The default keeps everything the
    accumulator kept, which is the honest choice but means the number describes
    a regime nobody deploys in; raising it to e.g. 0.05 answers "is the model
    calibrated where I would actually use it". Whichever you pick, print it --
    ECE is meaningless without the cut it was computed at, and it is a favourite
    place to hide a good-looking number.
    """
    keep = matched.scores >= min_score
    s = matched.scores[keep]
    y = matched.is_tp[keep].astype(float)
    if s.size == 0:
        raise ValueError(f"{matched.name or 'matched'}: no detections with score >= {min_score}")

    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    if strategy == "quantile":
        edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
        # Quantiles collapse when scores repeat; widen the ends so nothing
        # falls outside the outermost bins.
        edges[0] = min(edges[0], s.min())
        edges[-1] = max(edges[-1], s.max())
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"unknown strategy {strategy!r}, expected 'quantile' or 'uniform'")

    if edges.size < 2:
        # Every kept detection carries the identical score (a constant-score
        # decode, or a single detection). All n_bins+1 quantiles are that one
        # value, np.unique collapses them to a single edge, and a zero-bin
        # histogram makes np.bincount raise on a negative index. One bin around
        # the value is the correct degenerate answer: ECE is then just
        # |accuracy - confidence|.
        v = float(edges[0]) if edges.size else float(s[0])
        eps = max(abs(v), 1.0) * 1e-6
        edges = np.array([v - eps, v + eps])

    # right-closed bins so the top edge (score == max) lands in the last bin
    idx = np.clip(np.searchsorted(edges, s, side="left") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    count = np.bincount(idx, minlength=nb).astype(float)
    conf_sum = np.bincount(idx, weights=s, minlength=nb)
    acc_sum = np.bincount(idx, weights=y, minlength=nb)

    with np.errstate(invalid="ignore", divide="ignore"):
        conf = np.where(count > 0, conf_sum / np.maximum(count, 1), np.nan)
        acc = np.where(count > 0, acc_sum / np.maximum(count, 1), np.nan)

    gap = np.abs(acc - conf)
    # count.sum() == s.size > 0 by construction (every kept score lands in a
    # bin, and the one-bin fallback above guarantees a bin exists), but divide
    # defensively: an ECE of nan is a visible failure, an ECE of inf is not.
    total = float(count.sum())
    ece = float(np.nansum(np.where(count > 0, count * gap, 0.0)) / total) if total > 0 else float("nan")
    estimable = count >= min_bin_count
    # _finite strips the empty-bin nans; np.max over a slice that is all-nan
    # would warn and return nan silently.
    mce = float(_finite(gap[estimable]).max()) if estimable.any() else float("nan")

    return CalibrationResult(
        name=name if name is not None else matched.name,
        bin_edges=edges,
        bin_count=count,
        bin_confidence=conf,
        bin_accuracy=acc,
        ece=ece,
        mce=mce,
        brier=float(np.mean((s - y) ** 2)),
        n=int(s.size),
        strategy=strategy,
        min_score=float(min_score),
        iou_thr=matched.iou_thr,
        min_bin_count=min_bin_count,
        n_bins_requested=int(n_bins),
        n_bins_achieved=int(nb),
    )


def expected_calibration_error(
    matched: MatchedDetections,
    n_bins: int = 15,
    strategy: str = "quantile",
    min_score: float = MIN_SCORE,
) -> float:
    """Mass-weighted mean gap between confidence and empirical accuracy.

    Thin wrapper over `reliability_diagram`; MCE and the Brier score are on the
    returned `CalibrationResult`, so call that directly if you want more than
    one scalar. ECE is a summary of a curve and hides the *sign* of the error --
    a model overconfident at the top and underconfident at the bottom can score
    a lovely ECE. Plot the diagram.
    """
    return reliability_diagram(matched, n_bins=n_bins, strategy=strategy,
                               min_score=min_score).ece


def _json_floats(a: np.ndarray) -> list:
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, dtype=float)]


def _log_worthwhile(counts: np.ndarray, ratio: float = 20.0) -> bool:
    """A log y-axis earns its place only if the counts actually span decades."""
    c = counts[counts > 0]
    return bool(c.size and c.max() / c.min() > ratio)


# --------------------------------------------------------------------------
# plots -- return the figure, never call plt.show()
# --------------------------------------------------------------------------


def plot_threshold_sweep(sweep: SweepResult, xscale: str = "linear"):
    """P/R/F against tau on the left, the reachable P-R trajectory on the right.

    The curve matters more than its argmax: if F is flat from 0.25 to 0.55 then
    the "optimal" threshold is a coin flip and the reader should be able to see
    that instead of being handed four decimal places.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    for i, (series, label) in enumerate((
        (sweep.precision, "precision"),
        (sweep.recall, "recall"),
        (sweep.f_beta, f"F{sweep.beta:g}"),
    )):
        ax.plot(sweep.thresholds, series, lw=1.7, color=class_color(i), label=label)
    ax.axvline(sweep.best_threshold, color="#8C8C8C", ls="--", lw=1.2)
    ax.text(sweep.best_threshold, 0.97,
            f" F-opt {sweep.best_threshold:.3f}", fontsize=7, color="#555555",
            va="top")
    if sweep.target_threshold is not None:
        ax.axvline(sweep.target_threshold, color="#C44E52", ls=":", lw=1.4)
        ax.text(sweep.target_threshold, 0.02,
                f" P>={sweep.min_precision:.2f} @ {sweep.target_threshold:.3f}",
                fontsize=7, color="#C44E52")
    ax.set_xscale(xscale)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("confidence threshold tau")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower center")
    ax.set_title("operating characteristics vs threshold (class-pooled / micro)", fontsize=9)

    ax = axes[1]
    ax.plot(sweep.recall, sweep.precision, lw=1.7, color=class_color(3))
    ax.scatter([sweep.best_recall], [sweep.best_precision], s=55, zorder=3,
               facecolors="none", edgecolors="#8C8C8C", linewidths=1.8,
               label=f"F{sweep.beta:g}-optimal")
    if sweep.target_threshold is not None:
        ax.scatter([sweep.target_recall], [sweep.target_precision], s=55, zorder=3,
                   facecolors="none", edgecolors="#C44E52", linewidths=1.8,
                   label=f"P >= {sweep.min_precision:.2f}")
        ax.axhline(sweep.min_precision, color="#C44E52", ls=":", lw=1.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower left")
    # Not the same object as an AP curve: this is counted at real thresholds,
    # with no interpolation and no precision envelope.
    ax.set_title("achievable operating points (raw, un-enveloped)", fontsize=9)

    fig.suptitle(
        f"{sweep.name or 'model'}: where to set the threshold  "
        f"(IoU {sweep.iou_thr}, {sweep.n_gt} GT over {sweep.n_images} images)",
        fontsize=11,
    )
    # The caveats belong on the figure. A screenshot of it will outlive the
    # docstring that explains what it is not.
    fig.text(0.005, -0.015,
             "class-pooled (micro): dominated by the majority class, NOT comparable to the "
             "macro-averaged mAP table -- see sweep_per_class().\n"
             "tau and its precision/recall are selected IN-SAMPLE here: freeze tau on valid, "
             "quote operating_point() on test.",
             fontsize=7, va="top", color="#C44E52")
    fig.tight_layout()
    return fig


def plot_threshold_sweep_multi(sweeps: dict[str, SweepResult], min_precision: float | None = None,
                               xscale: str = "linear"):
    """Every model on one set of axes: precision, recall, F vs tau.

    The x-axis is shared but the taus are NOT comparable -- a softmax model and
    a focal-loss model live on different score scales. What is comparable is
    the height of each curve at its own best tau, which is why the markers are
    drawn. Read the shapes; ignore the horizontal positions.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), squeeze=False)
    axes = axes.ravel()
    panels = [("precision", "precision"), ("recall", "recall"), ("f_beta", "F-beta")]

    for i, (name, sw) in enumerate(sweeps.items()):
        c = class_color(i)
        for ax, (attr, _) in zip(axes, panels):
            ax.plot(sw.thresholds, getattr(sw, attr), lw=1.6, color=c,
                    label=f"{name} (F{sw.beta:g}={sw.best_f:.3f})")
        axes[2].scatter([sw.best_threshold], [sw.best_f], s=45, color=c, zorder=3)
        axes[0].scatter([sw.best_threshold], [sw.best_precision], s=45, color=c, zorder=3)
        axes[1].scatter([sw.best_threshold], [sw.best_recall], s=45, color=c, zorder=3)

    betas = {sw.beta for sw in sweeps.values()}
    if len(betas) > 1:
        # Different betas are different objectives; say so rather than letting
        # three curves labelled "F" imply they are the same quantity.
        panels[2] = ("f_beta", "F-beta  (MIXED beta: " +
                     ", ".join(f"{n}={sw.beta:g}" for n, sw in sweeps.items()) + ")")

    for ax, (_, title) in zip(axes, panels):
        ax.set_xscale(xscale)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("confidence threshold tau")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
    if min_precision is not None:
        axes[0].axhline(min_precision, color="#C44E52", ls=":", lw=1.2)
    axes[2].legend(fontsize=7, loc="lower center")
    fig.suptitle("threshold sweep, all models -- markers = each model's own F-optimum "
                 "(thresholds are not comparable across models, the curves are)",
                 fontsize=10)
    fig.text(0.005, -0.02,
             "Every F-beta in the legend is an IN-SAMPLE MAXIMUM over this same split -- the most "
             "overfit number this module can produce, and not a model ranking. Select tau on valid, "
             "then report operating_point(tau) on test.\n"
             "Curves are class-pooled (micro) and so are dominated by the majority class; the "
             "headline mAP table is macro-averaged.",
             fontsize=7, va="top", color="#C44E52")
    fig.tight_layout()
    return fig


def plot_reliability_diagram(cal: CalibrationResult):
    """Accuracy vs confidence with the bin-mass histogram underneath.

    The histogram is not decoration: a bin holding 4 detections can sit 0.6 off
    the diagonal and mean nothing, and without the counts the eye reads it as
    evidence.
    """
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#8C8C8C", ls="--", lw=1.2, label="perfect calibration")
    ok = cal.bin_count > 0
    ax.plot(cal.bin_confidence[ok], cal.bin_accuracy[ok], marker="o", ms=4.5, lw=1.6,
            color=class_color(0), label="observed")
    small = ok & (cal.bin_count < cal.min_bin_count)
    if small.any():
        ax.scatter(cal.bin_confidence[small], cal.bin_accuracy[small], s=70, zorder=3,
                   facecolors="none", edgecolors="#C44E52", linewidths=1.4,
                   label=f"n < {cal.min_bin_count} (not estimable)")
    for c, a, n in zip(cal.bin_confidence[ok], cal.bin_accuracy[ok], cal.bin_count[ok]):
        ax.vlines(c, min(c, a), max(c, a), color="#C44E52", lw=1.0, alpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(f"fraction correct (TP @ IoU {cal.iou_thr})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"{cal.name or 'model'}: ECE={cal.ece:.4f}  MCE={cal.mce:.4f}  "
                 f"Brier={cal.brier:.4f}\n"
                 f"{cal.n} detections, {cal.strategy} bins, score >= {cal.min_score:g}"
                 "  |  misses are not in this figure", fontsize=9)

    ax = axes[1]
    widths = np.diff(cal.bin_edges)
    ax.bar(cal.bin_edges[:-1], cal.bin_count, width=widths, align="edge",
           color=class_color(1), alpha=0.85)
    # Uniform bins span orders of magnitude and need a log axis; quantile bins
    # are equal-mass by construction and a log axis there prints six ticks
    # between 46 and 47.
    if _log_worthwhile(cal.bin_count):
        ax.set_yscale("log")
    ax.set_xlabel("confidence")
    ax.set_ylabel("detections")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    return fig


def plot_reliability_comparison(cals: dict[str, CalibrationResult]):
    """All models' reliability curves on one diagonal.

    This is where the softmax / focal-loss split becomes visible: focal-trained
    detectors sit far below the diagonal at the top end (a 0.9 does not mean
    90%), and no amount of mAP tells you that.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#8C8C8C", ls="--", lw=1.2)
    for i, (name, cal) in enumerate(cals.items()):
        ok = cal.bin_count >= cal.min_bin_count
        ax.plot(cal.bin_confidence[ok], cal.bin_accuracy[ok], marker="o", ms=4, lw=1.6,
                color=class_color(i),
                label=f"{name} ECE={cal.ece:.3f} ({cal.n_bins_achieved} {cal.strategy} bins)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("confidence")
    ax.set_ylabel("fraction correct")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")
    # The filter uses each result's OWN min_bin_count; hard-coding the module
    # default here would mislabel the panel whenever a caller passed something
    # else, which is exactly the kind of quiet caption error this repo hunts.
    thresholds = sorted({int(c.min_bin_count) for c in cals.values()})
    thr_txt = str(thresholds[0]) if len(thresholds) == 1 else "/".join(map(str, thresholds))
    ax.set_title(f"reliability (bins with n >= {thr_txt} only)", fontsize=9)

    ax = axes[1]
    counts: list[np.ndarray] = []
    for i, (name, cal) in enumerate(cals.items()):
        centres = 0.5 * (cal.bin_edges[:-1] + cal.bin_edges[1:])
        # log y-axis: drop empty bins rather than let them clip to the floor
        ok = cal.bin_count > 0
        ax.step(centres[ok], cal.bin_count[ok], where="mid", lw=1.5,
                color=class_color(i), label=name)
        counts.append(cal.bin_count[ok])
    if counts and _log_worthwhile(np.concatenate(counts)):
        ax.set_yscale("log")
    ax.set_xlabel("confidence")
    ax.set_ylabel("detections per bin")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax.set_title("score mass -- why the taus do not transfer between models", fontsize=9)

    quantile_binned = [n for n, c in cals.items() if c.strategy == "quantile"]
    caveat = ("Each ECE in the legend was computed on THAT model's own bin edges. "
              "Quantile edges are data-dependent, so these ECEs are not on a common partition "
              "and their ordering is partly a decoding policy (see this module's header, point 1). "
              "Re-bin with strategy='uniform' before quoting them side by side."
              if quantile_binned else
              "ECEs share a uniform partition; bin counts still differ if n_bins differed.")
    fig.text(0.005, -0.02, caveat, fontsize=7, va="top", color="#C44E52")
    fig.tight_layout()
    return fig
