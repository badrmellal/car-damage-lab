"""Metrics for a fine-grained taxonomy of small, thin objects on ~1-2k web-scraped images.

COCO mAP is wrong here in two separable ways, and each function exposes one *next to* the COCO number it
disagrees with: `build_eval` is a thin constructor over the same COCOeval `cdlab.evaluate` uses, and every
entry point returns stock macro AP/AP50 beside its own. "Stock" is literal -- `coco_*` rows are `useCats=1` on
the GT's untouched `area` whatever class mode the new number uses, so quoting one is quoting COCO.
(A) LOW SUPPORT: macro-averaging weighs a class with 8 val instances like one with 800, so the headline swings
on which rare class got lucky -- `headline_variants`. (B) SMALL AND THIN: COCO's s/m/l cuts are *absolute*
pixel areas (32^2, 96^2), which on variable-resolution photos mostly measure camera distance and resize policy
-- `stratified_ap` cuts on GT percentiles instead, and `iou_sweep` + `edge_tolerance_px` re-express an IoU
threshold as the pixel displacement it buys. `write_rankings` closes the loop: a metric earns its place only
by re-ranking systems, and a re-ranking inside the bootstrap interval means both are noise. `cdlab.report`
owns the <25-instance warning and the CIs; feed its orders in via `shared_orders`. CUT for the line budget:
the five plots, `maxdet_binding` (its one consequence is on `pooled_ap`), writing any `runs/*.json` but
rankings, and the whole NWD block -- the cheapest to lose, since C is free there so AP_NWD - AP_IoU is
positive by construction (NWD >= 0.5 buys displacement <= 0.693*C, IoU >= 0.5 buys <= h/3), its C-sensitivity
sweep did not fit either, and BENCHMARK.md never listed NWD anyway."""

from __future__ import annotations
import contextlib
import copy
import hashlib
import io
import json
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .evaluate import MAX_DETS, MIN_SCORE, NoDetections
from .viz import _finite

AXES = ("min_side", "min_side_rel", "log_aspect")
UNDERPOWERED = 25               # same gate as cdlab.report; applied by VariantResult.underpowered
UNRESOLVED_BAND = (0.05, 0.95)  # a sign-flip fraction in here resolves nothing; a keyword, not a literal
TAIL_FACTOR = 10                # min score above TAIL_FACTOR * MIN_SCORE => the PR tail was cut off
MIN_SYSTEMS_FOR_RULE = 12       # BENCHMARK.md's pre-registered tau rule is undefined below this
INF = 1e9                       # top stratum edge (COCO's own, on absolute area, is 1e10)

@dataclass
class VariantResult:
    """One metric variant, always carrying enough context to disbelieve it."""
    variant: str
    ap: float
    ap50: float
    ap_per_iou: np.ndarray             # [T] over this eval's iouThrs
    n_gt: int                          # non-ignored GT in THIS stratum
    n_dt: int                          # GLOBAL: evaluateImg stores the full dt list at EVERY areaRng and
    n_dt_ignored: int                  # varies only dtIgnore (cocoeval.py:306,310), so the in-stratum
    n_dt_in_stratum: int               # count is this one, n_dt - n_dt_ignored -- never n_dt
    class_names: list[str] | None = None
    iou_thrs: np.ndarray | None = field(repr=False, default=None)
    _precision: np.ndarray | None = field(repr=False, default=None)   # [T,R,K,1,M]
    _replicates: np.ndarray | None = field(repr=False, default=None)  # [B] AP50, shared orders
    underpowered = property(lambda s: s.n_gt < UNDERPOWERED)   # cdlab.report's gate, actually applied

def _surrogate(ann: dict, img: dict, axis: str | None) -> float:
    w, h = ann["bbox"][2], ann["bbox"][3]
    if axis is None:                       # COCO's convention for a box with no segmentation
        return float(w * h)
    if axis == "min_side":                 # what decides whether a thin box survives stride 32
        return float(min(w, h))
    if axis == "min_side_rel":             # resolution-agnostic version of the same
        return float(min(w, h) / np.sqrt(max(img["width"] * img["height"], 1e-9)))
    if axis == "log_aspect":
        return float(abs(np.log2(max(w, 1e-6) / max(h, 1e-6))))
    raise ValueError(f"unknown surrogate axis {axis!r}, expected one of {AXES}")

def _set_areas(coco: COCO, axis: str) -> None:
    """On a COCO *we own*; `coco.py:342` sets dt area to `bb[2]*bb[3]` and `_prepare` never recomputes it, so
    this reaches `evaluateImg`'s aRng test both sides. NEVER called with `axis=None`: `area` is the
    SEGMENTATION area, and w*h would migrate GT between COCO's own s/m/l buckets."""
    for ann in coco.anns.values():
        ann["area"] = _surrogate(ann, coco.imgs[ann["image_id"]], axis)

def load_gt(gt_json) -> COCO:
    """An already-loaded COCO is passed through, so a sweep parses the file once."""
    if isinstance(gt_json, COCO):
        return gt_json
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(gt_json))

def _as_preds(predictions) -> list[dict]:
    if isinstance(predictions, (str, Path)):
        predictions = json.loads(Path(predictions).read_text())
    preds = [dict(p) for p in predictions]
    if not preds:
        raise NoDetections("smallclass: empty prediction set")
    if (lo := min(p["score"] for p in preds)) > TAIL_FACTOR * MIN_SCORE:
        warnings.warn(f"predictions look thresholded (min score {lo:.3g}): every AP here is missing the "
                      "low-confidence tail of the PR curve", stacklevel=3)
    return preds

def build_eval(gt_json, predictions, *, use_cats: bool = True, iou_thrs=None,
               surrogate: str | None = None, area_rng=None, area_lbl=None) -> COCOeval:
    """Every metric goes through this, evaluate()d + accumulate()d. `surrogate` rewrites GT *and* dt areas on
    a private deepcopy so a reused COCO is never left rewritten; at `surrogate=None` nothing is touched,
    making the comparison rows bit-for-bit `cdlab.evaluate`'s own eval rather than a recompute on w*h."""
    gt, preds = load_gt(gt_json), _as_preds(predictions)
    if surrogate is not None:
        gt = copy.deepcopy(gt)
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(preds)
        if surrogate is not None:
            _set_areas(gt, surrogate), _set_areas(dt, surrogate)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.params.maxDets, ev.params.useCats = [1, 10, MAX_DETS], int(use_cats)
        if iou_thrs is not None:
            ev.params.iouThrs = np.asarray(iou_thrs, dtype=float)
        if area_rng is not None:
            ev.params.areaRng = [list(map(float, a)) for a in area_rng]
            ev.params.areaRngLbl = list(area_lbl or [f"s{i}" for i in range(len(area_rng))])
        ev.evaluate()
        ev.accumulate()
    return ev

def _ap(prec: np.ndarray, iou_idx: int | None = None, area_idx: int = 0) -> float:
    """COCOeval's own reduce (mean over entries > -1) at any area idx (`report._summarize_precision` pins 0)."""
    s = prec[:, :, :, area_idx, 2] if iou_idx is None else prec[iou_idx:iou_idx + 1, :, :, area_idx, 2]
    v = s[s > -1]
    return float(v.mean()) if v.size else float("nan")

def _n_classes(prec: np.ndarray, iou_idx: int, area_idx: int = 0) -> int:
    """Classes that contributed to the macro-average -- `report._count_classes`' rule."""
    return int(np.count_nonzero((prec[iou_idx, :, :, area_idx, 2] > -1).any(axis=0)))

def _flat(ev: COCOeval, area_idx: int = 0) -> list[dict]:
    p = ev.params      # evalImgs is flat [catIds][areaRng][imgIds], imgIds innermost (cocoeval.py:154)
    K = len(p.catIds) if p.useCats else 1
    A, I = len(p.areaRng), len(p.imgIds)
    E = (ev.evalImgs[k * A * I + area_idx * I + i] for k in range(K) for i in range(I))
    return [e for e in E if e is not None]

def _i50(ev: COCOeval) -> int:
    return int(np.argmin(np.abs(np.asarray(ev.params.iouThrs) - 0.5)))

def _result(ev: COCOeval, variant: str, class_names=None, area_idx: int = 0,
            replicates=None) -> VariantResult:
    prec, E, t, md = ev.eval["precision"], _flat(ev, area_idx), _i50(ev), ev.params.maxDets[-1]
    n_dt, n_ig = (int(sum(len(e["dtScores"][:md]) for e in E)),
                  int(sum(np.count_nonzero(np.asarray(e["dtIgnore"])[t, :md]) for e in E)))
    return VariantResult(
        variant=variant, ap=_ap(prec, None, area_idx), ap50=_ap(prec, t, area_idx),
        ap_per_iou=np.array([_ap(prec, i, area_idx) for i in range(prec.shape[0])]),
        n_gt=int(sum(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0) for e in E)),
        n_dt=n_dt, n_dt_ignored=n_ig, n_dt_in_stratum=n_dt - n_ig,
        class_names=list(class_names) if class_names else None, _replicates=replicates,
        iou_thrs=np.asarray(ev.params.iouThrs, float), _precision=prec[:, :, :, area_idx:area_idx + 1, :])
# --- 1. headline triad: class-agnostic, pooled, then macro ----------------------------------
def pooled_ap(ev: COCOeval, *, area_idx: int = 0, maxdet_idx: int = -1) -> np.ndarray:
    """AP^Pool (Dave et al. arXiv:2102.01066) -> [T]: matching stays class-correct, only the *ranking* pools,
    so variance is governed by the ~460 val boxes rather than 8 class-level coin flips -- and since a TP of
    any class must outrank an FP of any class, it is the only number here measuring cross-class score
    calibration, i.e. whether one deployment threshold is coherent at all. Recipe verbatim from
    `cocoeval.accumulate`, so single-class reproduces pycocotools; the maxDet slice below stops being a
    no-op the moment MAX_DETS binds, which is when AP^Fixed starts to matter."""
    p, E = ev.params, _flat(ev, area_idx)
    T, R, maxDet = len(p.iouThrs), len(p.recThrs), p.maxDets[maxdet_idx]
    if not E:
        return np.full(T, np.nan)
    scores = np.concatenate([np.asarray(e["dtScores"][:maxDet], dtype=float) for e in E])
    inds = np.argsort(-scores, kind="mergesort")
    dtm = np.concatenate([e["dtMatches"][:, :maxDet] for e in E], axis=1)[:, inds].astype(bool)
    dtIg = np.concatenate([e["dtIgnore"][:, :maxDet] for e in E], axis=1)[:, inds].astype(bool)
    npig = int(np.count_nonzero(np.concatenate([np.asarray(e["gtIgnore"]) for e in E]) == 0))
    if npig == 0:
        return np.full(T, np.nan)
    tp = np.cumsum(dtm & ~dtIg, axis=1).astype(float)                                   # [T, nd]
    fp = np.cumsum(~dtm & ~dtIg, axis=1).astype(float)
    rc, pr = tp / npig, tp / (fp + tp + np.spacing(1))
    pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]   # == cocoeval's backward envelope loop
    out = np.zeros(T)
    for t in range(T):
        q, ri = np.zeros(R), np.searchsorted(rc[t], p.recThrs, side="left")
        q[ri < pr.shape[1]] = pr[t][ri[ri < pr.shape[1]]]
        out[t] = q.mean()
    return out

def headline_variants(gt_json, predictions, class_names=None, *,
                      boot_orders=None) -> dict[str, VariantResult]:
    """{"class_agnostic", "pooled", "macro"} in that order; `macro` *is* stock COCO mAP, so the triad
    self-compares. `class_agnostic` is native `useCats=0` -- no relabelling, no tempfile -- and answers "did
    you find the damage" with no exposure to rare-class noise; a dent box on a scratch is a TP there, the
    difference from pooled. No `contiguous_to_cat`: COCOeval owns the category ids, so it was a no-op."""
    def boot(ev, **kw):
        return None if boot_orders is None else bootstrap_variant(ev, boot_orders, **kw)
    ev = build_eval(gt_json, predictions, use_cats=True)
    macro = _result(ev, "macro", class_names, replicates=boot(ev))
    pv = pooled_ap(ev)
    pooled = replace(macro, variant="pooled", ap=float(np.nanmean(pv)), ap50=float(pv[_i50(ev)]),
                     ap_per_iou=pv, _precision=None, _replicates=boot(ev, mode="pooled"))
    ev_ca = build_eval(gt_json, predictions, use_cats=False)
    return {"class_agnostic": _result(ev_ca, "class_agnostic", replicates=boot(ev_ca)),
            "pooled": pooled, "macro": macro}

def shared_orders(n_images: int, n_boot: int = 200, seed: int = 0) -> np.ndarray:
    """[B, n] image resamples, SAME seed as `report.bootstrap_ap50`. Identical NUMBERS are not identical
    PAIRING: that also needs `n_boot`, `n_images` and the image ORDER to coincide, and `build_eval` always
    scores every GT image id -- pass `image_ids=None` there or every sign-flip is fiction. See
    `orders_provenance`."""
    return np.random.default_rng(seed).integers(0, n_images, size=(n_boot, n_images))

def orders_provenance(orders, *, seed: int | None = None) -> dict:
    """Shape + hash of the order matrix: the only evidence two variants' replicates are actually paired."""
    a = np.ascontiguousarray(np.asarray(orders, dtype=np.int64))
    return {"seed": seed, "n_boot": int(a.shape[0]), "n_images": int(a.shape[1]),
            "orders_sha1": hashlib.sha1(a.tobytes()).hexdigest()[:16]}

def bootstrap_variant(ev: COCOeval, orders, *, mode: str = "macro", area_idx: int = 0,
                      verify_identity: bool = True, return_classes: bool = False):
    """AP50 per replicate, by permuting `evalImgs` -- `report._ResampleScorer`'s index surgery, needed only
    because pooled and stratified want the same orders through a different reduction; `ev` is restored on
    exit. `report`'s identity guard cannot reach these strides (A>1, `area_idx != 0`, `useCats=0` collapsing K
    to 1, a pooled reduction bypassing `accumulate()`), so identity is re-checked HERE -- a wrong stride gives
    plausible numbers and no exception. `report`'s class-set instrumentation is kept -- see the warning."""
    base, p0, pe0 = list(ev.evalImgs), copy.deepcopy(ev.params), copy.deepcopy(ev._paramsEval)
    K = len(p0.catIds) if p0.useCats else 1
    A, I, t = len(p0.areaRng), len(p0.imgIds), _i50(ev)
    orders = np.asarray(orders, dtype=int)
    if orders.ndim != 2 or orders.shape[1] != I:
        raise ValueError(f"orders must be [B, {I}] to index this eval's images, got {orders.shape} -- "
                         "an order built for a different image set is numerically fine and unpaired")
    ref = (pooled_ap(ev, area_idx=area_idx)[t] if mode == "pooled"
           else _ap(ev.eval["precision"], t, area_idx))
    ref_k = _n_classes(ev.eval["precision"], t, area_idx)
    def score(idx):
        ev.evalImgs = [base[k * A * I + a * I + i] for k in range(K) for a in range(A) for i in idx]
        params = copy.deepcopy(p0)
        params.imgIds = list(range(len(idx)))  # accumulate() set-intersects ids; real ids collapse dupes
        ev.params, ev._paramsEval = params, copy.deepcopy(params)
        if mode == "pooled":
            return pooled_ap(ev, area_idx=area_idx)[t], K
        with contextlib.redirect_stdout(io.StringIO()):
            ev.accumulate()
        pr = ev.eval["precision"]
        return _ap(pr, t, area_idx), _n_classes(pr, t, area_idx)
    out, kept = np.empty(len(orders), dtype=float), np.empty(len(orders), dtype=int)
    try:
        if verify_identity and abs(score(np.arange(I))[0] - ref) > 1e-9:
            raise AssertionError(f"identity resample did not reproduce this eval's own point estimate "
                                 f"(mode={mode}, area_idx={area_idx}, useCats={p0.useCats}, A={A}): the "
                                 "index arithmetic is wrong and every interval from it is fiction")
        for b, order in enumerate(orders):
            out[b], kept[b] = score(np.asarray(order, dtype=int))
    finally:
        ev.evalImgs, ev.params, ev._paramsEval = base, p0, pe0
        with contextlib.redirect_stdout(io.StringIO()):
            ev.accumulate()
    if (lost := int(np.count_nonzero(kept < ref_k))) > 0.05 * max(len(orders), 1):
        warnings.warn(f"bootstrap_variant: {lost}/{len(orders)} replicates macro-averaged over fewer than "
                      f"the reference {ref_k} classes -- the interval mixes image resampling with class-set "
                      "resampling; report.BootstrapResult.interval(full_class_set_only=True) is the "
                      "instrumented equivalent", stacklevel=2)
    return (out, kept) if return_classes else out
# --- 3. percentile strata on a surrogate scalar: scale AND thinness, one mechanism ----------
def surrogate_values(coco, axis: str, *, scored_only: bool = True) -> np.ndarray:
    """Per-GT-box surrogate scalar (CocoData, COCO, or path). Derive cuts in ORIGINAL coordinates once, freeze
    into runs/config.json, never re-derive per model. `scored_only` aligns the cut population with the scored
    one: `iscrowd=1` GT are never scored (cocoeval.py:251) and w<=1 / h<=1 junk hits `_surrogate`'s 1e-6 guard
    at |log2| ~= 20, dragging percentiles into the thinnest stratum. Still stratified, just no vote."""
    if hasattr(coco, "anns_by_image"):
        pairs = [(a, coco.images[i]) for i, anns in coco.anns_by_image.items() for a in anns]
    else:
        g = load_gt(coco)
        pairs = [(a, g.imgs[a["image_id"]]) for a in g.anns.values()]
    ok = (lambda a: not a.get("iscrowd", 0) and a["bbox"][2] > 1 and a["bbox"][3] > 1) if scored_only \
        else (lambda a: True)
    return np.array([_surrogate(a, im, axis) for a, im in pairs if ok(a)])

def derive_cuts(values, percentiles=(25, 50, 75)) -> tuple[list[float], list[float]]:
    """(cut values, the percentiles they came from). Print each as `value (Pxx)`: derived, not chosen. Ties are
    NOT deduped here -- `_strata` does it, and `0.0 (P25)` beside `0.0 (P50)` is how you see a mass point."""
    v = _finite(np.asarray(values, dtype=float))
    return [float(x) for x in np.percentile(v, list(percentiles))], [float(p) for p in percentiles]

def _strata(gt, axis: str | None, cuts=None, percentiles=(25, 50, 75)):
    """A genuine PARTITION, asserted. `np.percentile` ties -- a mass point at 0 on |log2(w/h)|, integer sides
    on `min_side` -- used to yield overlapping ranges scoring the same GT twice under distinct quartile
    labels. Deduped; tied cuts collapse into ONE real stratum and the caller is told."""
    if axis is None:
        return [[0.0, INF]], ["all"]
    if cuts is None:
        cuts, _ = derive_cuts(surrogate_values(gt, axis), percentiles)
    e = [*sorted({0.0, *(float(c) for c in cuts if 0.0 < float(c) < INF)}), INF]
    assert all(a < b for a, b in zip(e, e[1:])), f"stratum edges not strictly increasing: {e}"
    if (empty := len(cuts) + 1 - (len(e) - 1)) > 0:
        warnings.warn(f"{axis}: {empty} of {len(cuts) + 1} strata are empty (tied/out-of-range cuts "
                      f"{[round(float(c), 6) for c in cuts]}); the quartile reading is void", stacklevel=3)
    rngs = [[-INF if i == 0 else e[i], np.nextafter(e[i + 1], 0.0)] for i in range(len(e) - 1)]
    lbls: list[str] = []      # stratum 0 runs to -INF because a detection with non-positive w or h has a
    for lo, (_, hi) in zip(e, rngs):    # NEGATIVE surrogate, and a 0.0 floor would drop it out of every
        l = f"{axis}[{lo:.3g},{hi:.3g})" if hi < 0.9 * INF else f"{axis}[{lo:.3g},inf)"   # stratum at once
        lbls.append(l + "'" * sum(x.rstrip("'") == l for x in lbls))   # %.3g ties get primed apart
    return rngs, lbls

def _guard_strata(gt, predictions, *, use_cats: bool, axis: str | None, n_gt: int) -> VariantResult:
    """BENCHMARK 3.3 guard 1, on the DEFAULT path and not only at `axis=None`: an all-selecting bucket must
    reproduce the unstratified AP to 1e-9 and hold exactly the GT it scores. Reference range [-INF, INF], not
    COCO's [0, 1e10]: a detection with non-positive w*h -- which this export's w<=1 GT produce -- is silently
    ignored by stock COCO's own "all" bucket, a gap that is COCO's and not the stratifier's."""
    ref = _result(build_eval(gt, predictions, use_cats=use_cats,
                             area_rng=[[-INF, INF]], area_lbl=["all"]), "unstratified")
    if axis is not None:
        ident = _result(build_eval(gt, predictions, use_cats=use_cats, surrogate=axis,
                                   area_rng=[[-INF, INF]], area_lbl=["all"]), "identity")
        assert abs(ident.ap50 - ref.ap50) < 1e-9, (ident.ap50, ref.ap50)
    assert n_gt == ref.n_gt, f"strata are not a partition: {n_gt} != {ref.n_gt} unstratified GT"
    return ref

def stratified_ap(gt_json, predictions, *, axis: str, cuts=None, percentiles=(25, 50, 75),
                  use_cats: bool = False, boot_orders=None) -> dict[str, VariantResult]:
    """Percentile strata on `axis`, plus COCO's absolute all/small/medium/large beside them -- the disagreement
    is the table's point. `coco_*` is `useCats=1` on the untouched `area`, exactly the AP/APs/APm/APl
    `cdlab.evaluate.evaluate` prints regardless of `use_cats`, so quoting one as COCO is safe and comparing it
    to a percentile row is not. `use_cats=False` here is ~14 boxes a cell; EVERY row takes `boot_orders`."""
    gt = load_gt(gt_json)
    rngs, lbls = _strata(gt, axis, cuts, percentiles)
    ev = build_eval(gt, predictions, use_cats=use_cats, surrogate=axis, area_rng=rngs, area_lbl=lbls)
    def boot(e, a):
        return None if boot_orders is None else bootstrap_variant(e, boot_orders, area_idx=a)
    out = {l: _result(ev, l, area_idx=a, replicates=boot(ev, a)) for a, l in enumerate(lbls)}
    ev_c = build_eval(gt, predictions, use_cats=True)          # stock COCO areaRng, for comparison
    out |= {l: _result(ev_c, l, area_idx=a, replicates=boot(ev_c, a)) for a, l in
            enumerate(["coco_all", "coco_small", "coco_medium", "coco_large"])}
    _guard_strata(gt, predictions, use_cats=use_cats, axis=axis, n_gt=sum(out[l].n_gt for l in lbls))
    return out
# --- 4. AP over an IoU grid, crossed with the thinness strata, on a displacement axis -------
def edge_tolerance_px(iou, median_short_side: float) -> np.ndarray:
    """d = h(1-t)/(1+t): the per-edge displacement in px that IoU threshold t still accepts on a box of short
    side h. Read vs BENCHMARK 3.10's jitter band: above it the model is the limit, inside it the labels."""
    t = np.asarray(iou, dtype=float)
    return median_short_side * (1.0 - t) / (1.0 + t)

def iou_sweep(gt_json, predictions, *, iou_thrs=None, axis: str | None = "log_aspect", cuts=None,
              percentiles=(50,), use_cats: bool = False) -> dict[str, np.ndarray]:
    """Keys: one per stratum -> [T], plus "iou_thrs", "n_gt|<s>", "n_dt_in|<s>", "short_side_px|<s>", and TWO
    anchors, because they are different numbers and one used to ship under the other's name: "coco_ap50"/
    "coco_ap75" are always stock macro COCO (`useCats=1`, what a reader quotes), "class_agnostic_*" the
    class-blind pair. The curve is at `use_cats`, so the MATCHING anchor lands on it (asserted at
    `axis=None`); the partition is checked on every call."""
    grid = np.round(np.arange(0.05, 0.96, 0.05) if iou_thrs is None else np.asarray(iou_thrs, float), 6)
    gt = load_gt(gt_json)
    rngs, lbls = _strata(gt, axis, cuts, percentiles)
    ev = build_eval(gt, predictions, use_cats=use_cats, iou_thrs=grid, surrogate=axis,
                    area_rng=rngs, area_lbl=lbls)
    out: dict[str, np.ndarray] = {"iou_thrs": grid}
    for a, lbl in enumerate(lbls):
        r = _result(ev, lbl, area_idx=a)
        out[lbl], out[f"n_gt|{lbl}"] = r.ap_per_iou, np.array([r.n_gt])
        out[f"n_dt_in|{lbl}"] = np.array([r.n_dt_in_stratum])   # BENCHMARK 3.3: per-stratum dt count
        px = [min(x["bbox"][2], x["bbox"][3]) for x in gt.anns.values()      # h for edge_tolerance_px
              if rngs[a][0] <= _surrogate(x, gt.imgs[x["image_id"]], axis) <= rngs[a][1]]
        out[f"short_side_px|{lbl}"] = np.array([np.median(px) if px else np.nan])
    for tag, uc in (("coco", True), ("class_agnostic", False)):
        p = build_eval(gt, predictions, use_cats=uc).eval["precision"]
        out[f"{tag}_ap50"], out[f"{tag}_ap75"] = np.array([_ap(p, 0)]), np.array([_ap(p, 5)])
    _guard_strata(gt, predictions, use_cats=use_cats, axis=axis,
                  n_gt=sum(int(out[f"n_gt|{l}"][0]) for l in lbls))
    if axis is None:                       # only then is the stock eval the same population
        anchor = "coco" if use_cats else "class_agnostic"
        for tau, key in ((0.50, f"{anchor}_ap50"), (0.75, f"{anchor}_ap75")):
            j = int(np.argmin(np.abs(grid - tau)))
            if abs(grid[j] - tau) < 1e-9:
                assert abs(out[lbls[0]][j] - out[key][0]) < 1e-9, (tau, out[lbls[0]][j], out[key][0])
    return out
# --- 2. rankings: does any of this actually re-rank anything? -------------------------------
def _scored(s: dict[str, float]) -> dict[str, float]:
    """A non-finite AP (empty stratum, class absent, NoDetections) is UNSCORABLE, not worst: ranking it last
    asserts "beaten by every measured system", which the data does not say; and several nan tied at -inf
    also distorted tau_b's own tie correction."""
    return {k: float(v) for k, v in s.items() if np.isfinite(float(v))}

def collect_rankings(variant_scores: dict[str, dict[str, float]]) -> dict:
    """-> {variant: {"order": [best..worst], "rank": {sys: 1..n}, "unscorable": [no finite score]}}."""
    out = {}
    for v, s in variant_scores.items():
        f = _scored(s)
        o = sorted(f, key=lambda k: (-f[k], k))
        out[v] = {"order": o, "rank": {k: i + 1 for i, k in enumerate(o)},
                  "unscorable": sorted(set(s) - set(f))}
    return out

def kendall_tau_vs_reference(variant_scores: dict[str, dict[str, float]],
                             reference: str = "macro_ap50") -> dict[str, float]:
    """tau_b against the macro-AP50 ordering, over systems both variants score FINITELY. Checkpoints count as
    systems: at 3 models x 1 checkpoint tau is a coin flip -- hence >=4 saved per model, and the rule gate."""
    from scipy.stats import kendalltau
    ref, out = _scored(variant_scores[reference]), {}
    for v, sc in variant_scores.items():
        f = _scored(sc)
        common = [s for s in ref if s in f]
        out[v] = (float(kendalltau([ref[s] for s in common], [f[s] for s in common]).statistic)
                  if len(common) >= 3 else float("nan"))
    return out

def sign_flip_fraction(replicates: dict[str, dict[str, np.ndarray]], a: str, b: str) -> dict[str, float]:
    """Per variant, the fraction of SHARED replicates in which `a` outscores `b` -- not a p-value; the pair is
    "unresolved" under that variant iff the fraction is in `UNRESOLVED_BAND`. A variant missing either system
    is absent here -- hence `write_rankings`' "not_computed", so {} cannot read as "resolved"."""
    out = {}
    for v, per_system in replicates.items():
        xa, xb = per_system.get(a), per_system.get(b)
        if xa is None or xb is None:
            continue
        xa, xb = np.asarray(xa, float), np.asarray(xb, float)
        if xa.shape == xb.shape and xa.size:
            out[v] = float(np.mean(xa > xb))
    return out

def write_rankings(runs_dir, variant_scores: dict[str, dict[str, float]],
                   replicates: dict[str, dict[str, np.ndarray]] | None = None, *,
                   reference: str = "macro_ap50", boot_orders=None, seed: int | None = None,
                   band: tuple[float, float] = UNRESOLVED_BAND) -> Path:
    """`runs/rankings.json`: the pre-registered decision rule beside the numbers it judges, a flag saying if
    it is applicable at this n (tau beside it at n=3 reads as though the test ran), and the bootstrap
    provenance -- seed, n_boot, n_images, order hash."""
    systems = sorted({s for v in variant_scores.values() for s in v})
    lo, hi = float(band[0]), float(band[1])
    pairs = {}
    for a, b in ((x, y) for i, x in enumerate(systems) for y in systems[i + 1:]):
        f = sign_flip_fraction(replicates or {}, a, b)
        pairs[f"{a}|{b}"] = {"flip": f, "unresolved": {v: bool(lo <= x <= hi) for v, x in f.items()},
                             "not_computed": sorted(set(variant_scores) - set(f))}
    ok = len(systems) >= MIN_SYSTEMS_FOR_RULE
    payload = {
        "reference": reference, "systems": systems, "n_systems": len(systems), "pairs": pairs,
        "unresolved_band": [lo, hi],
        "bootstrap": orders_provenance(boot_orders, seed=seed) if boot_orders is not None else {},
        "point_scores": {v: {s: float(x) for s, x in sc.items()} for v, sc in variant_scores.items()},
        "rankings": collect_rankings(variant_scores),
        "kendall_tau_vs_reference": kendall_tau_vs_reference(variant_scores, reference),
        "decision_rule": (
            "Pre-registered in BENCHMARK.md before these numbers existed: if tau_b(macro AP50, every "
            f"variant) > 0.9 across >= {MIN_SYSTEMS_FOR_RULE} systems, COCO mAP was adequate on this "
            "dataset and NO metric contribution is claimed. 'flip' is a fraction of shared replicates, "
            "not a p-value; inside 'unresolved_band' the pair is unresolved."),
        "decision_rule_applicable": ok,
        "decision_rule_status": ("EVALUATED" if ok else
            f"NOT EVALUATED -- the rule needs >= {MIN_SYSTEMS_FOR_RULE} systems, this artifact has "
            f"{len(systems)}. At that n tau_b is close to a coin flip, so the tau values below neither "
            "pass nor fail it."),
    }
    path = Path(runs_dir) / "rankings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path
