"""The README results table, generated from `runs/` artifacts -- never typed.

Why this file exists: a hand-maintained results table is the single easiest
place in a benchmark repo to be quietly wrong. Numbers get pasted during a
debugging session, one model gets re-trained and its row does not, a footnote
says "640px" while the code says 616. Nothing in the repo can detect any of
that, and a reader has no way to tell an honest table from a hopeful one.

So the table is a *derived* file. Every cell here has a path to an artifact on
disk (see BENCHMARK.md section 2 for the column-by-column source list), the
block is written between HTML comment markers so regenerating is idempotent,
and the provenance footer is stamped with values the caller passes in -- this
module never calls `datetime.now()`, `torch.__version__` or `pick_device()`
itself, because a "pure input -> same output" generator is the only kind whose
output you can diff in CI.

What this module refuses to do:
  * invent a missing number. A run without `bench.json`, or an `EvalResult`
    without a test split, renders as an em dash and a footnote, never as 0.0.
  * bold a winner whose confidence interval overlaps the runner-up. If the
    split cannot resolve the gap, the table does not claim it.
  * present a declared geometry as a measured one. Column 3 carries a dagger
    whenever it came from a config string rather than from an observed input
    tensor (BENCHMARK.md section 3.8's behavioural fingerprint).

Bootstrap CIs (BENCHMARK.md section 3.2) are read from `runs/uncertainty.json`
when a previous step wrote one, and otherwise computed here from the committed
`predictions.json` files. The computation resamples *images*, shares one
resample across all models so the paired delta cancels shared image difficulty,
and reuses COCOeval's `evalImgs` rather than assigning a with-replacement list
to `params.imgIds` -- COCOeval de-duplicates `imgIds`, which would silently
score a ~63%-unique subset.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .evaluate import MAX_DETS, MIN_SCORE, EvalResult
from .viz import _finite, plot_latency_vs_accuracy, plot_model_comparison

# Markers are configurable because BENCHMARK.md section 2 specifies BENCH:* while
# the older README convention was RESULTS:*. Both are just this pair of strings.
DEFAULT_MARKER = "BENCH"

# Splits are ordered so the *test* split -- the one that may be looked at once --
# is what the headline column reports, with valid shown beside it and labelled.
HEADLINE_SPLIT = "test"
SELECTION_SPLIT = "valid"

DASH = "—"  # every missing cell, so a reader can grep for holes
DAGGER = "†"  # "declared in a config, not observed from a tensor"
DDAGGER = "‡"  # "this is p90, not p95 -- benchmark_latency does not record p95"


# --------------------------------------------------------------------------
# artifact loading
# --------------------------------------------------------------------------


@dataclass
class RunArtifacts:
    """Everything one `runs/<model>/` directory has to say, plus what it lacks.

    `notes` is the important field: this class never raises on a partial run,
    it records what was missing so the renderer can footnote it. A benchmark
    generator that crashes on an incomplete run gets run with `try/except`
    around it, and then nobody notices the hole.
    """

    slug: str                                   # directory name, e.g. "rfdetr"
    path: Path
    metrics: dict[str, dict] = field(default_factory=dict)   # split -> metrics.json payload
    bench: dict | None = None
    predictions: Path | None = None
    notes: list[str] = field(default_factory=list)

    # -- naming ------------------------------------------------------------
    @property
    def name(self) -> str:
        """Display name: whatever `evaluate()` was called with, else the dir."""
        for payload in self.metrics.values():
            if payload.get("name"):
                return str(payload["name"])
        if self.bench and self.bench.get("name"):
            return str(self.bench["name"])
        return self.slug

    # -- accuracy ----------------------------------------------------------
    def metric(self, key: str, split: str) -> float | None:
        payload = self.metrics.get(split)
        if not payload:
            return None
        v = payload.get("metrics", {}).get(key)
        return None if v is None else float(v)

    def class_names(self) -> list[str]:
        for split in (HEADLINE_SPLIT, SELECTION_SPLIT):
            payload = self.metrics.get(split)
            if payload and payload.get("class_names"):
                return list(payload["class_names"])
        for payload in self.metrics.values():
            if payload.get("class_names"):
                return list(payload["class_names"])
        return []

    def per_class_ap50(self, split: str) -> list[float]:
        payload = self.metrics.get(split) or {}
        return [float(v) for v in payload.get("per_class_ap50", [])]

    def eval_result(self, split: str) -> EvalResult | None:
        """Rehydrate an `EvalResult` so `cdlab.viz` plots it unchanged.

        `_precision` stays None -- PR curves need the COCOeval tensor, which
        `save_result` does not persist. Anything that only reads `.metrics`
        (`plot_model_comparison`) works off this.
        """
        payload = self.metrics.get(split)
        if not payload:
            return None
        return EvalResult(
            name=self.name,
            metrics={k: float(v) for k, v in payload.get("metrics", {}).items()},
            per_class_ap=[float(v) for v in payload.get("per_class_ap", [])],
            per_class_ap50=[float(v) for v in payload.get("per_class_ap50", [])],
            class_names=list(payload.get("class_names", [])),
            n_predictions=int(payload.get("n_predictions", 0)),
        )

    # -- cost --------------------------------------------------------------
    @property
    def params_m(self) -> float | None:
        """nb03 never wrote `params`; `plot_latency_vs_accuracy` silently
        substitutes 20M for a missing value, so read it explicitly here and
        return None rather than let a default reach the table."""
        if not self.bench:
            return None
        v = (self.bench.get("params") or {}).get("total_m")
        return None if v is None else float(v)

    def latency_stage(self, stage: str) -> dict | None:
        """Staged latency if the run has it, flat `benchmark_latency` output
        otherwise (only ever counted as `forward` -- a flat number measured
        around `model(...)` is not an end-to-end number)."""
        if not self.bench:
            return None
        lat = self.bench.get("latency")
        if not isinstance(lat, dict):
            return None
        if stage in lat and isinstance(lat[stage], dict):
            return dict(lat[stage])
        if "median_ms" in lat:
            return dict(lat, _unstaged=True) if stage == "forward" else None
        return None

    @property
    def device(self) -> str | None:
        if self.bench and self.bench.get("device"):
            return str(self.bench["device"])
        return None


def _read_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_run(run_dir: str | Path) -> RunArtifacts:
    """Load one `runs/<model>/` directory. Never raises on a partial run."""
    run_dir = Path(run_dir)
    run = RunArtifacts(slug=run_dir.name, path=run_dir)

    # nb02/nb03 currently write a single `metrics.json` evaluated on the *valid*
    # split (see their `cfg["splits"]["valid"]` call sites). BENCHMARK.md moves
    # to `metrics_<split>.json`; support both, and attribute the legacy file to
    # the split it was actually computed on rather than to `test`.
    for path in sorted(run_dir.glob("metrics*.json")):
        payload = _read_json(path)
        if not isinstance(payload, dict):
            run.notes.append(f"{path.name} is missing or unparseable")
            continue
        m = re.fullmatch(r"metrics_(\w+)\.json", path.name)
        split = m.group(1) if m else str(payload.get("split", SELECTION_SPLIT))
        run.metrics[split] = payload

    if not run.metrics:
        run.notes.append("no metrics.json -- nothing to report for this run")

    bench_path = run_dir / "bench.json"
    if bench_path.exists():
        payload = _read_json(bench_path)
        if isinstance(payload, dict):
            run.bench = payload
        else:
            run.notes.append("bench.json is unparseable")
    else:
        run.notes.append("no bench.json -- cost columns unavailable")

    for candidate in ("predictions.json", "predictions.json.gz"):
        p = run_dir / candidate
        if p.exists():
            run.predictions = p
            break

    if run.bench is not None and run.params_m is None:
        run.notes.append("bench.json has no `params` block (count_params was not saved)")

    return run


def discover_runs(runs_dir: str | Path) -> list[RunArtifacts]:
    """Every immediate subdirectory of `runs/` that holds a metrics or bench file.

    Sorted by name so the table order is stable across machines -- a table that
    reorders itself produces noisy diffs and invites "did the numbers change?"
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    out = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if not any(d.glob("metrics*.json")) and not (d / "bench.json").exists():
            continue
        out.append(load_run(d))
    return out


def load_config(runs_dir: str | Path) -> dict:
    """`runs/config.json` written by nb01: class names, label maps, splits, stats."""
    payload = _read_json(Path(runs_dir) / "config.json")
    return payload if isinstance(payload, dict) else {}


# --------------------------------------------------------------------------
# confidence intervals
# --------------------------------------------------------------------------


@dataclass
class Interval:
    point: float
    lo: float
    hi: float
    n_boot: int = 0
    level: float = 0.95
    source: str = "bootstrap"
    # Plain percentile bootstrap: no bias correction, no acceleration. AP on a
    # ~200-image split is a bounded, skewed statistic, so this interval is
    # anti-conservative and is NOT guaranteed to contain `point` -- see
    # `contains_point`. Named here so the footer can say which method produced
    # the number instead of implying BCa.
    method: str = "percentile (uncorrected)"

    def overlaps(self, other: "Interval") -> bool:
        return not (self.hi < other.lo or other.hi < self.lo)

    @property
    def contains_point(self) -> bool:
        return self.lo <= self.point <= self.hi

    def fmt(self, digits: int = 3) -> str:
        return f"{self.point:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


@dataclass
class BootstrapResult:
    """Per-replicate AP50 samples, one shared resample across models.

    Keeping the raw samples (rather than only the interval) is what makes the
    *paired* delta possible after the fact: the same replicate index means the
    same image multiset for every model, so `delta_ci` cancels the "this split
    happened to be easy" component that dominates a small val set.
    """

    samples: dict[str, np.ndarray]
    point: dict[str, float]
    n_boot: int
    seed: int
    split: str = SELECTION_SPLIT
    # Contributing classes per replicate, and in the unresampled reference.
    #
    # This is the disclosure for a real defect in the estimator: COCOeval leaves
    # a whole class at -1 when a resample happens to contain no instances of it
    # (`npig == 0`), and the AP50 reduction averages over the entries that are
    # > -1. So a replicate that drops a rare class is a macro-average over a
    # SMALLER class set. The sampling distribution then mixes "resampled images"
    # with "resampled class set", which is not the estimator whose uncertainty
    # is being claimed. On this dataset -- heavy imbalance, rare classes with
    # tens of boxes -- that is not hypothetical.
    n_classes: dict[str, np.ndarray] = field(default_factory=dict)
    reference_n_classes: dict[str, int] = field(default_factory=dict)

    def missing_class_replicates(self, model: str) -> int:
        """Replicates that scored fewer classes than the unresampled reference."""
        counts = self.n_classes.get(model)
        ref = self.reference_n_classes.get(model)
        if counts is None or ref is None or counts.size == 0:
            return 0
        return int((counts < ref).sum())

    def interval(self, model: str, level: float = 0.95,
                 full_class_set_only: bool = False) -> Interval | None:
        """Percentile interval over the replicate AP50s.

        `full_class_set_only=True` keeps only the replicates that scored the
        same class set as the unresampled reference, which is the estimator the
        caption claims (resample images, hold the class set fixed). It is off by
        default because on a small split it can discard most of the replicates,
        and an interval built from 12 of 2000 draws is worse than a disclosed
        mixed one. Either way `missing_class_replicates` reports the count.
        """
        s = self.samples.get(model)
        if s is None or s.size == 0:
            return None
        if full_class_set_only:
            counts = self.n_classes.get(model)
            ref = self.reference_n_classes.get(model)
            if counts is not None and ref is not None and counts.size == s.size:
                s = s[counts >= ref]
            if s.size == 0:
                return None
        lo, hi = np.percentile(s, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
        return Interval(self.point[model], float(lo), float(hi), int(s.size), level)

    def delta_ci(self, a: str, b: str, level: float = 0.95) -> Interval | None:
        """CI on AP50(a) - AP50(b) under the shared resample."""
        sa, sb = self.samples.get(a), self.samples.get(b)
        if sa is None or sb is None or sa.size != sb.size or sa.size == 0:
            return None
        d = sa - sb
        lo, hi = np.percentile(d, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
        return Interval(self.point[a] - self.point[b], float(lo), float(hi), int(d.size), level)

    def to_json(self) -> dict:
        models: dict[str, dict] = {}
        for m in self.samples:
            iv = self.interval(m)
            # n_boot=0 (or a model whose replicates all failed) has a point
            # estimate and no interval. Writing `lo: null` is honest; crashing
            # on `None.lo` loses the point estimate too.
            models[m] = {
                "point": self.point[m],
                "lo": None if iv is None else iv.lo,
                "hi": None if iv is None else iv.hi,
                "level": None if iv is None else iv.level,
                "n_boot": 0 if iv is None else iv.n_boot,
                "method": None if iv is None else iv.method,
                # the class-set disclosure, written next to the interval it
                # qualifies rather than left to a reader to reconstruct
                "classes_scored": self.reference_n_classes.get(m),
                "replicates_missing_a_class": self.missing_class_replicates(m),
            }
        return {
            "split": self.split,
            "n_boot": self.n_boot,
            "seed": self.seed,
            "metric": "AP50",
            "resamples": "images, with replacement; shared across models (paired)",
            "models": models,
        }


def _summarize_precision(precision: np.ndarray, iou_idx: int | None) -> float:
    """COCOeval's own `_summarize` reduction: mean over every entry > -1.

    area=all (index 0), maxDets=100 (index 2), matching `evaluate()`'s
    `params.maxDets = [1, 10, MAX_DETS]`.

    Note what "> -1" quietly does: `cocoeval.py` leaves a whole class at -1 when
    that class has no GT in the evaluated image set, so this is a macro-average
    over the classes that happened to be present, not over a fixed class list.
    `_count_classes` measures which case you are in.
    """
    s = precision[:, :, :, 0, 2] if iou_idx is None else precision[iou_idx : iou_idx + 1, :, :, 0, 2]
    valid = s[s > -1]
    return float(valid.mean()) if valid.size else float("nan")


def _count_classes(precision: np.ndarray, iou_idx: int | None) -> int:
    """How many classes contributed to `_summarize_precision` on this eval."""
    s = precision[:, :, :, 0, 2] if iou_idx is None else precision[iou_idx : iou_idx + 1, :, :, 0, 2]
    return int((s > -1).any(axis=(0, 1)).sum())


class _ResampleScorer:
    """One model's COCOeval, evaluated once, re-accumulated per replicate.

    `evaluate()` is the expensive call (it does all the IoU work); `accumulate()`
    is cheap. `evalImgs` is a flat list laid out `[catIds][areaRng][imgIds]` with
    imgIds innermost (`cocoeval.py`, the `evaluate()` comprehension), so a
    resample is a pure index permutation of that list -- and unlike assigning
    duplicated ids to `params.imgIds`, duplicates survive.
    """

    def __init__(self, gt, predictions: Sequence[dict], image_ids: Sequence[int]):
        from pycocotools.cocoeval import COCOeval

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dt = gt.loadRes([dict(p) for p in predictions])
            ev = COCOeval(gt, dt, iouType="bbox")
            ev.params.imgIds = list(image_ids)
            ev.params.maxDets = [1, 10, MAX_DETS]
            ev.evaluate()
        self._ev = ev
        self._base = list(ev.evalImgs)
        self._n_img = len(ev.params.imgIds)
        self._n_cat = len(ev.params.catIds)
        self._n_area = len(ev.params.areaRng)
        self._params = copy.deepcopy(ev.params)

        # Reference point estimate, taken through the *untouched* COCOeval path
        # before any surgery. This is what `score()` is checked against: a check
        # that compares score(identity) to score(identity) only proves the call
        # is deterministic, not that the flat-list index arithmetic is right.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ev.accumulate()
        prec = ev.eval["precision"]
        self.reference_ap50 = _summarize_precision(prec, 0)
        self.reference_ap = _summarize_precision(prec, None)
        self.reference_n_classes = _count_classes(prec, 0)

    def score(self, order: np.ndarray) -> tuple[float, float, int]:
        """(AP50, AP, classes that contributed to AP50) for one image resample.

        The class count is the third value because it is the thing that makes a
        replicate non-comparable to the reference: a resample missing every
        instance of a rare class silently drops it from the macro-average.
        """
        ev, I, K, A = self._ev, self._n_img, self._n_cat, self._n_area
        idx = np.asarray(order, dtype=int)
        n = idx.size
        ev.evalImgs = [
            self._base[k * A * I + a * I + i]
            for k in range(K)
            for a in range(A)
            for i in idx
        ]
        # Renumber to 0..n-1: accumulate() intersects params.imgIds with
        # _paramsEval.imgIds through a *set*, so real ids would collapse the
        # duplicates we just deliberately created.
        params = copy.deepcopy(self._params)
        params.imgIds = list(range(n))
        ev.params = params
        ev._paramsEval = copy.deepcopy(params)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ev.accumulate()
        prec = ev.eval["precision"]
        return (_summarize_precision(prec, 0), _summarize_precision(prec, None),
                _count_classes(prec, 0))


def bootstrap_ap50(
    gt_json: str | Path,
    predictions_by_model: dict[str, Sequence[dict]],
    n_boot: int = 200,
    seed: int = 0,
    image_ids: Sequence[int] | None = None,
    split: str = SELECTION_SPLIT,
    verify_identity: bool = True,
) -> BootstrapResult:
    """Paired image-level bootstrap on AP50.

    One resample per replicate, shared by every model, so `delta_ci` is a paired
    interval. `n_boot` defaults low enough to run in a smoke test; BENCHMARK.md
    section 3.2 asks for >= 2000 for anything published.

    Scope, and it belongs in the caption: this interval holds the trained weights
    fixed and resamples only the evaluation images. It is a *lower bound* on
    total uncertainty -- training-seed variance is not in it. The interval is a
    plain percentile interval, uncorrected (no BCa).

    Second scope note, recorded on the result rather than only mentioned here: a
    replicate that omits every instance of a rare class macro-averages over one
    fewer class. `BootstrapResult.missing_class_replicates` counts those, this
    function warns when they are common, and `to_json` writes the count next to
    the interval.
    """
    from pycocotools.coco import COCO

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO(str(gt_json))
    ids = sorted(gt.getImgIds()) if image_ids is None else list(image_ids)
    # COCOeval does `p.imgIds = list(np.unique(p.imgIds))`, so a caller passing
    # duplicates would leave len(ids) != the eval's image count, and the flat
    # `evalImgs` stride arithmetic in `score()` would then read out of the wrong
    # (category, area) block -- wrong numbers, no exception. De-duplicate here,
    # preserving order, and take the index bound from COCOeval itself below.
    deduped = list(dict.fromkeys(int(i) for i in ids))
    if len(deduped) != len(ids):
        warnings.warn(
            f"bootstrap_ap50: image_ids contained {len(ids) - len(deduped)} duplicate id(s); "
            "COCOeval de-duplicates them, so they are dropped here too.",
            stacklevel=2,
        )
    ids = deduped

    scorers: dict[str, _ResampleScorer] = {}
    point: dict[str, float] = {}
    for name, preds in predictions_by_model.items():
        if not preds:
            continue
        scorer = _ResampleScorer(gt, preds, ids)
        scorers[name] = scorer
        point[name] = scorer.reference_ap50

    # The index bound is COCOeval's own image count, never len(ids): they agree
    # only because of the de-duplication above, and this is the value the flat
    # evalImgs layout is actually strided by.
    n = next(iter(scorers.values()))._n_img if scorers else len(ids)
    for name, scorer in scorers.items():
        if scorer._n_img != n:
            raise AssertionError(
                f"{name}: COCOeval kept {scorer._n_img} images but another model kept {n} -- "
                "the resample order cannot be shared, so the pairing would be meaningless"
            )

    if verify_identity and scorers:
        # Guard on private-API surgery: the identity resample must reproduce the
        # reference AP50 -- which came from stock COCOeval, not from this class --
        # or the index arithmetic is wrong and every interval below is fiction.
        for name, scorer in scorers.items():
            again, _, _ = scorer.score(np.arange(n))
            if abs(again - point[name]) > 1e-9:
                raise AssertionError(
                    f"identity resample did not reproduce stock COCOeval AP50 for {name}: "
                    f"{again!r} != {point[name]!r}"
                )

    rng = np.random.default_rng(seed)
    samples = {name: np.empty(n_boot, dtype=float) for name in scorers}
    n_classes = {name: np.empty(n_boot, dtype=int) for name in scorers}
    for b in range(n_boot):
        order = rng.integers(0, n, size=n)  # shared across models: this is the pairing
        for name, scorer in scorers.items():
            samples[name][b], _, n_classes[name][b] = scorer.score(order)

    result = BootstrapResult(
        samples=samples, point=point, n_boot=n_boot, seed=seed, split=split,
        n_classes=n_classes,
        reference_n_classes={k: s.reference_n_classes for k, s in scorers.items()},
    )
    for name in scorers:
        missing = result.missing_class_replicates(name)
        if n_boot and missing > 0.05 * n_boot:
            warnings.warn(
                f"bootstrap_ap50: {missing}/{n_boot} replicates for {name} scored fewer than the "
                f"reference {result.reference_n_classes[name]} classes -- a resample dropped every "
                "instance of a rare class, so those replicates macro-average over a smaller class "
                "set. The interval mixes image resampling with class-set resampling; see "
                "BootstrapResult.interval(full_class_set_only=True).",
                stacklevel=2,
            )
    return result


def load_uncertainty(runs_dir: str | Path, split: str = HEADLINE_SPLIT) -> dict[str, Interval]:
    """Read `runs/uncertainty.json` if a previous step wrote one.

    Tolerant of the two shapes the offline re-scoring script may emit, because
    the table must degrade to "no CI column content" rather than crash if the
    schema drifts.
    """
    payload = _read_json(Path(runs_dir) / "uncertainty.json")
    if not isinstance(payload, dict):
        return {}
    if payload.get("split") not in (None, split):
        return {}
    models = payload.get("models", payload)
    out: dict[str, Interval] = {}
    for name, entry in models.items():
        if not isinstance(entry, dict):
            continue
        block = entry.get("AP50") if isinstance(entry.get("AP50"), dict) else entry
        try:
            out[str(name)] = Interval(
                point=float(block["point"]),
                lo=float(block["lo"]),
                hi=float(block["hi"]),
                n_boot=int(block.get("n_boot", payload.get("n_boot", 0))),
                level=float(block.get("level", 0.95)),
                source="runs/uncertainty.json",
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


# --------------------------------------------------------------------------
# consistency checks
# --------------------------------------------------------------------------


def reconcile_intervals(
    runs: Sequence[RunArtifacts],
    intervals: dict[str, Interval],
    split: str,
    tol: float = 1e-3,
) -> tuple[dict[str, Interval], list[str]]:
    """Drop any interval whose own point estimate disagrees with `metrics.json`.

    An interval and a point estimate printed in the same cell must describe the
    same number. They come from different files (`uncertainty.json` re-scores
    `predictions.json`; `metrics.json` was written by the notebook), so one of
    them can be from an earlier training run. Showing the pair anyway is worse
    than showing no interval: it looks like corroboration.
    """
    by_name = {r.name: r for r in runs}
    kept: dict[str, Interval] = {}
    problems: list[str] = []
    for name, iv in intervals.items():
        stored = by_name[name].metric("AP50", split) if name in by_name else None
        if stored is not None and np.isfinite(stored) and abs(stored - iv.point) > tol:
            problems.append(
                f"{name}: interval from {iv.source} is centred on AP50={iv.point:.4f} but "
                f"metrics for split '{split}' say {stored:.4f} -- one artifact is stale; CI withheld"
            )
            continue
        kept[name] = iv
    return kept, problems


def check_consistency(runs: Sequence[RunArtifacts], split: str = HEADLINE_SPLIT) -> list[str]:
    """Problems that should stop a *published* table (CLI `--strict`).

    The macro-mean check is the one that matters: `evaluate()` records NaN for a
    class COCOeval never scored, while COCOeval averages only over the category
    ids it kept. Those two can disagree without anything looking wrong.
    """
    problems: list[str] = []
    for run in runs:
        payload = run.metrics.get(split)
        if not payload:
            continue
        ap = run.metric("AP", split)
        per_class = np.asarray(payload.get("per_class_ap", []), dtype=float)
        if ap is not None and per_class.size:
            macro = float(_finite(per_class).mean())
            if not np.isfinite(macro) or abs(macro - ap) > 1e-6:
                problems.append(
                    f"{run.name}: macro-mean(per_class_ap)={macro:.6f} != metrics['AP']={ap:.6f} "
                    f"on split '{split}'"
                )
        names = payload.get("class_names") or []
        if names and len(per_class) and len(names) != len(per_class):
            problems.append(f"{run.name}: {len(names)} class names vs {len(per_class)} per-class AP values")

    class_sets = {tuple(r.class_names()) for r in runs if r.class_names()}
    if len(class_sets) > 1:
        problems.append(f"models disagree on the class list: {sorted(class_sets)}")
    return problems


# --------------------------------------------------------------------------
# markdown rendering
# --------------------------------------------------------------------------


def _fmt(v: float | None, digits: int = 3) -> str:
    if v is None or not np.isfinite(v):
        return DASH
    return f"{v:.{digits}f}"


def _fmt_ms(v: float | None) -> str:
    return DASH if v is None or not np.isfinite(v) else f"{v:.1f}"


def input_geometry(run: RunArtifacts) -> tuple[str, bool]:
    """(cell text, measured?) for the input-megapixel column.

    Only a behavioural fingerprint (BENCHMARK.md section 3.8 -- the shape of the
    tensor actually handed to the network) yields a real number. A declared
    square `resolution` can be converted but is marked; a declared short side
    cannot be converted at all without the aspect ratio, and inventing one here
    is exactly the kind of quiet fiction this module exists to prevent.
    """
    bench = run.bench or {}
    fp = bench.get("fingerprint") or {}
    hw = fp.get("input_hw") or fp.get("shape")
    if isinstance(hw, (list, tuple)) and len(hw) >= 2:
        h, w = float(hw[-2]), float(hw[-1])
        return f"{h * w / 1e6:.2f}", True
    if bench.get("resolution"):
        r = float(bench["resolution"])
        return f"{r * r / 1e6:.2f}{DAGGER}", False
    if bench.get("short_side"):
        return f"{int(bench['short_side'])}px short side{DAGGER}", False
    return DASH, False


def reportable(runs: Sequence[RunArtifacts]) -> list[RunArtifacts]:
    """Runs with at least one scored split. A run with nothing but a broken
    `bench.json` becomes a footnote, not a row of em dashes -- an all-empty row
    reads like a model that scored zero."""
    return [r for r in runs if r.metrics]


def winner_by_paired_delta(
    boot: BootstrapResult, candidates: Sequence[str], best: str, level: float = 0.95,
) -> tuple[bool, list[str]]:
    """Is `best` resolvably ahead of every other candidate, paired?

    This is what the shared resample was FOR. `Interval.overlaps` on two
    marginal intervals is a substantially weaker test: both intervals carry the
    "this split happened to be easy" variance, which the pairing cancels
    exactly, so on a small val split a genuinely resolvable gap routinely prints
    unbolded. The paired interval on AP50(a) - AP50(b) is the right test, and
    it is only available because `bootstrap_ap50` shares one resample order
    across models.
    """
    notes: list[str] = []
    resolved = True
    for other in candidates:
        if other == best:
            continue
        d = boot.delta_ci(best, other, level=level)
        if d is None:
            resolved = False
            notes.append(f"no paired samples for {best} vs {other}")
            continue
        notes.append(f"{best} − {other} = {d.fmt()}")
        if d.lo <= 0:
            resolved = False
    return resolved, notes


def headline_table(
    runs: Sequence[RunArtifacts],
    intervals: dict[str, Interval] | None = None,
    split: str = HEADLINE_SPLIT,
    selection_split: str | None = SELECTION_SPLIT,
    boot: BootstrapResult | None = None,
    level: float = 0.95,
) -> str:
    """The eight-column table of BENCHMARK.md section 2.

    Bolding rule, enforced here rather than by the author:

      * with a `BootstrapResult` (`boot`), the best AP50 is bold only if the
        PAIRED delta interval against every other model excludes zero. This is
        the test the shared resample exists to make possible.
      * without one, it falls back to "the best marginal interval clears every
        other marginal interval" -- a strictly weaker, more conservative test.
      * no CI at all, no bold.

    `selection_split` is dropped when it equals the headline split -- printing
    the same numbers under two headings invites the reader to treat one of them
    as an independent confirmation of the other.

    Returns the markdown. `deltas` (the paired comparisons that produced the
    bolding decision) are available via `headline_table_with_deltas`.
    """
    table, _ = headline_table_with_deltas(
        runs, intervals=intervals, split=split, selection_split=selection_split,
        boot=boot, level=level,
    )
    return table


def headline_table_with_deltas(
    runs: Sequence[RunArtifacts],
    intervals: dict[str, Interval] | None = None,
    split: str = HEADLINE_SPLIT,
    selection_split: str | None = SELECTION_SPLIT,
    boot: BootstrapResult | None = None,
    level: float = 0.95,
) -> tuple[str, list[str]]:
    """`headline_table`, plus the paired delta intervals behind the bolding."""
    intervals = intervals or {}
    runs = reportable(runs)
    show_selection = bool(selection_split) and selection_split != split
    # Do not promise a CI column when no model has one: "[95% CI]" over a column
    # of bare point estimates is a claim about the numbers below it.
    any_ci = any(r.name in intervals for r in runs)
    ci_header = f" [{level:.0%} CI]" if any_ci else ""
    header = (
        f"| Model | Params (M) | Input MPx | AP50 {split}{ci_header} | AP {split} | "
        + (f"AP50 {selection_split} | " if show_selection else "")
        + "Forward ms (p50/p95) | End-to-end ms (p50) |"
    )
    sep = "|---|---:|---:|---:|---:|" + ("---:|" if show_selection else "") + "---:|---:|"
    if not runs:
        return ("_No scored runs found under `runs/`. Nothing to report -- this is not a zero._", [])

    ap50s = {r.name: r.metric("AP50", split) for r in runs}
    scored = {k: v for k, v in ap50s.items() if v is not None and np.isfinite(v)}
    winner = None
    deltas: list[str] = []
    if scored:
        best = max(scored, key=scored.get)
        if boot is not None and len(scored) > 1:
            resolved, deltas = winner_by_paired_delta(boot, list(scored), best, level=level)
            if resolved:
                winner = best
        else:
            best_ci = intervals.get(best)
            others = [intervals.get(k) for k in scored if k != best]
            if best_ci is not None and others and all(
                o is not None and not best_ci.overlaps(o) for o in others
            ):
                winner = best

    lines = [header, sep]
    for run in runs:
        name = run.name
        ap50 = ap50s[name]
        ci = intervals.get(name)
        # An interval without a point estimate is not a result. If this model
        # was never scored on the headline split, the cell stays empty even
        # though a bootstrap over some other split may exist for it.
        if ap50 is None or not np.isfinite(ap50):
            cell = DASH
        elif ci is not None:
            cell = f"{ap50:.3f} [{ci.lo:.3f}, {ci.hi:.3f}]"
        else:
            cell = f"{ap50:.3f}"
        if winner == name and cell != DASH:
            cell = f"**{cell}**"

        mpx, _ = input_geometry(run)
        fwd = run.latency_stage("forward") or {}
        p50 = fwd.get("p50_ms", fwd.get("median_ms"))
        p95 = fwd.get("p95_ms", fwd.get("p90_ms"))
        p95_mark = "" if "p95_ms" in fwd else (DDAGGER if p95 is not None else "")
        e2e = run.latency_stage("e2e") or {}
        e2e_p50 = e2e.get("p50_ms", e2e.get("median_ms"))

        selection_cell = (
            f"{_fmt(run.metric('AP50', selection_split))} | " if show_selection else ""
        )
        lines.append(
            f"| {name} | {_fmt(run.params_m, 1)} | {mpx} | {cell} | "
            f"{_fmt(run.metric('AP', split))} | {selection_cell}"
            f"{_fmt_ms(p50)} / {_fmt_ms(p95)}{p95_mark} | {_fmt_ms(e2e_p50)} |"
        )
    return "\n".join(lines), deltas


def per_class_table(
    runs: Sequence[RunArtifacts],
    split: str = HEADLINE_SPLIT,
    support: dict[str, int] | None = None,
    underpowered_below: int = 25,
    support_split: str = SELECTION_SPLIT,
) -> str:
    """Per-class AP50, one column per model, with val support counts.

    A class with 8 instances weighs the same as one with 205 inside COCO mAP
    (those are this export's train tail and valid maximum; the "800" an earlier
    revision quoted was a train count in a sentence about val support).
    Marking the low-support classes UNDERPOWERED is what stops a reader treating
    a rare-class coin flip as a model difference (BENCHMARK.md section 3.4).

    Rows are keyed by CLASS NAME, never by position. Aligning per-class AP by
    index into whichever run happens to have the longest `class_names` list
    prints one model's class-k score under another model's class-k name the
    moment two runs order their classes differently -- with no visible symptom,
    because every cell still contains a plausible number. Each model's values
    are zipped with that model's OWN class list here, and a disagreement in
    ordering is stated in the table rather than silently absorbed.
    """
    runs = [r for r in reportable(runs) if r.per_class_ap50(split)]
    if not runs:
        return f"_no per-class data in `runs/*/metrics*.json` for split `{split}`._"

    # per-model {class name: AP50}, built from that model's own class list
    per_model: dict[str, dict[str, float]] = {}
    unnamed: list[str] = []
    orders: list[tuple[str, ...]] = []
    for run in runs:
        cn = run.class_names()
        vals = run.per_class_ap50(split)
        if not cn:
            unnamed.append(run.name)
            continue
        if len(cn) != len(vals):
            unnamed.append(run.name)
            continue
        orders.append(tuple(cn))
        per_model[run.name] = dict(zip(cn, vals))

    if not per_model:
        return (f"_per-class AP is present for split `{split}` but no run carries a matching "
                "`class_names` list, so the rows cannot be labelled. Refusing to align by "
                "position._")

    # row order: the longest class list, then any name only some models have
    names = list(max(orders, key=len))
    for order in orders:
        for cls in order:
            if cls not in names:
                names.append(cls)

    cols = [r.name for r in runs if r.name in per_model]
    header = "| Class | n (" + support_split + ") | " + " | ".join(cols) + " |"
    sep = "|---|---:|" + "---:|" * len(cols)
    lines = [header, sep]

    for cls in names:
        n = None if support is None else support.get(cls)
        if n is None:
            n_cell = DASH
        elif n == 0:
            n_cell = "0 (not scored)"
        elif n < underpowered_below:
            n_cell = f"{n} ⚠"
        else:
            n_cell = str(n)
        cells = [_fmt(per_model[col].get(cls)) for col in cols]
        lines.append(f"| {cls} | {n_cell} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append(
        f"⚠ = fewer than {underpowered_below} instances in the {support_split} split: "
        "**underpowered**, no winner should be read off that row."
    )
    if len(set(orders)) > 1:
        lines.append("")
        lines.append(
            "**Note:** the runs do not agree on the class list or its order; rows are matched by "
            "class NAME and a model missing a class shows " + DASH + "."
        )
    if unnamed:
        lines.append("")
        lines.append(
            "**Note:** omitted from this table (no usable `class_names` in `metrics.json`, so its "
            "values cannot be labelled): " + ", ".join(f"`{u}`" for u in unnamed) + "."
        )
    return "\n".join(lines)


def ci_provenance(intervals: dict[str, Interval], boot: BootstrapResult | None = None) -> str | None:
    """One sentence describing exactly what the CI column is.

    `--n-boot 50` and the >= 2000 replicates BENCHMARK.md asks for produce
    cells that look identical in the README -- both say "95% CI" -- while the
    first one's 2.5th percentile is the 2nd order statistic. The replicate
    count, the level, the seed, the resampling unit, the estimator method and
    the artifact the numbers came from all have to be printed, or the column is
    not checkable.
    """
    if not intervals:
        return None
    n_boots = sorted({iv.n_boot for iv in intervals.values()})
    levels = sorted({iv.level for iv in intervals.values()})
    sources = sorted({iv.source for iv in intervals.values()})
    methods = sorted({iv.method for iv in intervals.values()})

    def _join(vals, fmt=str):
        return "/".join(fmt(v) for v in vals)

    bits = [
        f"{_join(n_boots)} bootstrap replicates",
        f"{_join(levels, lambda v: f'{v:.0%}')} percentile interval",
        f"method: {_join(methods)} -- no bias correction or acceleration, so it is "
        "anti-conservative on a small split and need not bracket the point estimate",
        "resampling unit: evaluation images, with replacement, one shared resample across models "
        "(weights held fixed -- training-seed variance is NOT in these intervals)",
        f"source: {_join(sources, lambda v: f'`{v}`')}",
    ]
    if boot is not None:
        bits.append(f"seed `{boot.seed}`, scored on split `{boot.split}`")
        missing = {m: boot.missing_class_replicates(m) for m in boot.samples}
        flagged = {m: v for m, v in missing.items() if v}
        if flagged:
            bits.append(
                "replicates that dropped a rare class entirely (and so macro-averaged over fewer "
                "classes): " + ", ".join(f"{m} {v}/{boot.n_boot}" for m, v in flagged.items())
            )
    off = [m for m, iv in intervals.items() if not iv.contains_point]
    if off:
        bits.append("point estimate falls OUTSIDE its own interval for " + ", ".join(off)
                    + " (a known property of the uncorrected percentile method)")
    return "CI: " + "; ".join(bits) + "."


def selection_bias_warning(split: str, requested: str | None = None) -> str | None:
    """The disclosure owed when the headline split IS the selection split.

    `HEADLINE_SPLIT` and `SELECTION_SPLIT` are defined precisely to keep these
    apart, and the fallback path drops the distinction at the exact moment it
    matters: a README that names `valid` in its header still reads as a
    held-out benchmark to everyone who has not read the notebooks.
    """
    if split != SELECTION_SPLIT:
        return None
    asked = f"No `{requested}` metrics exist under `runs/`. " if requested and requested != split else ""
    return (
        f"> **⚠ These numbers are on the `{split}` split, which is the split used for early "
        f"stopping, checkpoint selection and threshold picking. They are therefore an "
        f"OPTIMISTICALLY BIASED estimate of held-out performance, not a benchmark result.** "
        f"{asked}Treat the gaps between models as indicative only, and re-run on a genuinely "
        f"held-out `{HEADLINE_SPLIT}` split before quoting any of this as a benchmark."
    )


def provenance_footer(
    *,
    device: str,
    torch_version: str,
    resolution: str,
    split: str,
    generated_at: str,
    runs_dir: str = "runs",
    git_sha: str | None = None,
    config_sha: str | None = None,
    extra: dict[str, str] | None = None,
    notes: Iterable[str] = (),
    ci_note: str | None = None,
    bold_rule: str | None = None,
    deltas: Iterable[str] = (),
) -> str:
    """The stamp that makes the table checkable. Every value is an argument.

    `generated_at` in particular is passed in, not read from the clock, so this
    function is pure and its output is diffable in CI.
    """
    bits = [
        f"device `{device}`",
        f"torch `{torch_version}`",
        f"resolution `{resolution}`",
        f"headline split `{split}`",
        f"`MIN_SCORE={MIN_SCORE}`, `MAX_DETS={MAX_DETS}`",
    ]
    if git_sha:
        bits.append(f"git `{git_sha}`")
    if config_sha:
        bits.append(f"`config.json` sha256 `{config_sha[:12]}`")
    for k, v in (extra or {}).items():
        bits.append(f"{k} `{v}`")

    bold_rule = bold_rule or (
        "Bold marks a result whose interval clears every other model's; an unbolded best cell "
        "means the split cannot resolve the gap."
    )
    lines = [
        f"_Generated by `python -m cdlab.report` from `{runs_dir}/` artifacts on {generated_at}. "
        "Do not edit by hand -- edits between the markers are overwritten._",
        "",
        "<sub>" + " · ".join(bits) + "</sub>",
        "",
        f"<sub>{DAGGER} declared in a config, not measured from the tensor the model actually received. "
        f"{DDAGGER} p90, not p95 -- that run recorded flat `benchmark_latency` output. "
        + bold_rule + "</sub>",
    ]
    if ci_note:
        lines += ["", "<sub>" + ci_note + "</sub>"]
    deltas = list(deltas)
    if deltas:
        lines += ["", "<sub>Paired AP50 deltas (same resampled image multiset for both models):<br>"
                  + "<br>".join(f"· {d}" for d in deltas) + "</sub>"]
    notes = list(notes)
    if notes:
        lines += ["", "<sub>Incomplete artifacts:<br>" + "<br>".join(f"· {n}" for n in notes) + "</sub>"]
    return "\n".join(lines)


def render_report(
    runs: Sequence[RunArtifacts],
    *,
    device: str,
    torch_version: str,
    resolution: str,
    generated_at: str,
    split: str = HEADLINE_SPLIT,
    selection_split: str | None = SELECTION_SPLIT,
    intervals: dict[str, Interval] | None = None,
    support: dict[str, int] | None = None,
    figures: Sequence[str] = (),
    runs_dir: str = "runs",
    git_sha: str | None = None,
    config_sha: str | None = None,
    boot: BootstrapResult | None = None,
    requested_split: str | None = None,
    figure_notes: Sequence[str] = (),
) -> str:
    """The whole injected block: headline table, per-class table, figures, footer."""
    intervals = intervals or {}
    notes = [f"`{r.slug}`: {n}" for r in runs for n in r.notes] + list(figure_notes)
    table, deltas = headline_table_with_deltas(
        runs, intervals=intervals, split=split, selection_split=selection_split, boot=boot,
    )
    parts: list[str] = []
    # The selection-bias disclosure goes ABOVE the table. A caveat under a
    # results block is a caveat nobody reads.
    bias = selection_bias_warning(split, requested_split)
    if bias:
        parts += [bias, ""]
    parts += [
        table,
        "",
        f"**Per-class AP50 ({split})**",
        "",
        per_class_table(runs, split=split, support=support),
    ]
    if figures:
        parts += ["", *[f"![{Path(f).stem}]({f})" for f in figures]]
    bold_rule = (
        "Bold marks a result whose PAIRED bootstrap delta against every other model excludes zero "
        "(the pairing cancels the shared 'this split was easy' variance); an unbolded best cell "
        "means the split cannot resolve the gap."
        if boot is not None else
        "Bold marks a result whose marginal CI clears every other model's -- a conservative test, "
        "since both intervals carry the shared image-difficulty variance a paired delta would "
        "cancel; an unbolded best cell means this test cannot resolve the gap."
    )
    parts += [
        "",
        provenance_footer(
            device=device,
            torch_version=torch_version,
            resolution=resolution,
            split=split,
            generated_at=generated_at,
            runs_dir=runs_dir,
            git_sha=git_sha,
            config_sha=config_sha,
            notes=notes,
            ci_note=ci_provenance(intervals, boot),
            bold_rule=bold_rule,
            deltas=deltas,
        ),
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------


def make_figures(
    runs: Sequence[RunArtifacts],
    out_dir: str | Path,
    split: str = HEADLINE_SPLIT,
    dpi: int = 140,
    dry_run: bool = False,
    notes: list[str] | None = None,
) -> list[Path]:
    """Comparison + speed/accuracy figures, straight from `cdlab.viz`.

    Returns only the figures it could actually produce -- a run set with no
    `bench.json` gets the accuracy figure and no latency figure, rather than a
    latency figure full of defaults. `dry_run` returns the same path list
    without touching the disk, so `--check` stays read-only.

    Individual MODELS can also be missing from a figure (no metrics for this
    split, no forward latency). That is not silent: every omission is appended
    to `notes` (pass a list) so the caller can footnote it in the block, and the
    same text is drawn on the figure itself. A model absent from a chart with no
    explanation reads as a model that was not run at all.
    """
    out_dir = Path(out_dir)
    written: list[Path] = []
    notes = notes if notes is not None else []

    if not dry_run:
        import matplotlib

        matplotlib.use("Agg", force=False)  # never pop a window from a generator
        out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    results = {}
    missing_accuracy: list[str] = []
    for run in runs:
        res = run.eval_result(split)
        if res is not None and res.metrics:
            results[run.name] = res
        elif run.metrics:
            missing_accuracy.append(run.name)
    if results:
        if missing_accuracy:
            notes.append(
                f"`model_comparison.png` omits {', '.join(missing_accuracy)}: no metrics for "
                f"split `{split}`"
            )
        p = out_dir / "model_comparison.png"
        if not dry_run:
            fig = plot_model_comparison(results)
            _annotate_omissions(fig, missing_accuracy, f"no metrics for split '{split}'")
            fig.savefig(p, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        written.append(p)

    rows = []
    missing_latency: list[str] = []
    for run in runs:
        fwd = run.latency_stage("forward") or {}
        ms = fwd.get("p50_ms", fwd.get("median_ms"))
        ap50 = run.metric("AP50", split)
        if ms is None or ap50 is None or not np.isfinite(ap50):
            if run.metrics:
                missing_latency.append(run.name)
            continue
        # params_m is ALWAYS present, None included. Omitting the key lets
        # `plot_latency_vs_accuracy` fall back to its 20M default and size the
        # marker off a number nobody measured -- the exact thing `params_m`
        # returns None to prevent.
        rows.append({
            "name": run.name,
            "ms": float(ms),
            "AP50": float(ap50),
            "params_m": None if run.params_m is None else round(run.params_m, 1),
        })
    if rows:
        if missing_latency:
            notes.append(
                f"`latency_vs_accuracy.png` omits {', '.join(missing_latency)}: no forward latency "
                "in `bench.json`"
            )
        p = out_dir / "latency_vs_accuracy.png"
        if not dry_run:
            fig = plot_latency_vs_accuracy(rows)
            _annotate_omissions(fig, missing_latency, "no forward latency in bench.json")
            fig.savefig(p, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        written.append(p)

    return written


def _annotate_omissions(fig, omitted: Sequence[str], why: str) -> None:
    if not omitted:
        return
    fig.text(0.005, -0.02, f"not shown: {', '.join(omitted)} -- {why}",
             fontsize=7, va="top", color="#C44E52")


# --------------------------------------------------------------------------
# README injection
# --------------------------------------------------------------------------


def inject_into_readme(
    readme_path: str | Path,
    table_md: str,
    marker: str = DEFAULT_MARKER,
    create_if_missing: bool = True,
) -> bool:
    """Replace the text between `<!-- MARKER:START -->` and `<!-- MARKER:END -->`.

    Idempotent by construction: the markers are kept, only the span between them
    is rewritten, so running this a hundred times yields one block. Returns True
    if the file changed, so a `--check` caller can fail CI on a stale README
    without diffing the file itself.
    """
    readme_path = Path(readme_path)
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"

    if start in table_md or end in table_md:
        raise ValueError("generated block contains the markers themselves -- that would nest")

    text = readme_path.read_text() if readme_path.exists() else ""
    block = f"{start}\n{table_md.rstrip()}\n{end}"

    n_start, n_end = text.count(start), text.count(end)
    if n_start > 1 or n_end > 1:
        raise ValueError(f"{readme_path}: found {n_start} start and {n_end} end markers, expected one each")
    if n_start != n_end:
        raise ValueError(f"{readme_path}: unbalanced markers ({n_start} start, {n_end} end)")

    if n_start == 0:
        if not create_if_missing:
            raise ValueError(f"{readme_path}: markers {start} / {end} not found")
        new = (text.rstrip() + "\n\n## Results\n\n" + block + "\n") if text.strip() else block + "\n"
    else:
        pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
        new = pattern.sub(lambda _: block, text, count=1)

    if new == text:
        return False
    readme_path.parent.mkdir(parents=True, exist_ok=True)
    readme_path.write_text(new)
    return True


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _support_counts(cfg: dict, split: str) -> dict[str, int] | None:
    stats = (cfg.get("stats") or {}).get(f"{split}_per_class")
    return {str(k): int(v) for k, v in stats.items()} if isinstance(stats, dict) else None


def _gt_json_for(cfg: dict, split: str) -> Path | None:
    entry = (cfg.get("splits") or {}).get(split) or {}
    p = entry.get("annotations")
    return Path(p) if p else None


def predictions_match_split(preds: Sequence[dict], gt_json: str | Path,
                            run_name: str = "") -> list[str]:
    """Reasons to believe `preds` were NOT produced on the split in `gt_json`.

    `predictions.json` carries no split tag, and Roboflow numbers image ids per
    split starting at 0 -- so a valid-split predictions file can satisfy
    `loadRes`'s "results are not in the GT" assertion against a *test* GT and
    yield a nonsense interval with no error anywhere. `reconcile_intervals`
    catches it only when a `metrics.json` exists for that split, which is
    exactly the case the fallback path does not have.

    Checked here: every predicted image id must exist in the GT, and the
    predictions must cover a plausible share of the GT images.
    """
    from pycocotools.coco import COCO

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO(str(gt_json))
    gt_ids = set(int(i) for i in gt.getImgIds())
    pred_ids = {int(p["image_id"]) for p in preds}
    problems: list[str] = []
    unknown = pred_ids - gt_ids
    if unknown:
        problems.append(
            f"{run_name}: {len(unknown)} predicted image id(s) are absent from `{gt_json}` "
            f"-- these predictions were made on a different split"
        )
    covered = len(pred_ids & gt_ids)
    if gt_ids and covered < 0.5 * len(gt_ids):
        problems.append(
            f"{run_name}: predictions cover only {covered}/{len(gt_ids)} images of `{gt_json}` "
            "-- likely a different split (image ids restart at 0 in every Roboflow split, so a "
            "mismatched file can still load without error)"
        )
    return problems


def _load_predictions(run: RunArtifacts) -> list[dict]:
    if run.predictions is None:
        return []
    if run.predictions.suffix == ".gz":
        import gzip

        with gzip.open(run.predictions, "rt") as f:
            payload = json.load(f)
    else:
        payload = _read_json(run.predictions)
    return payload if isinstance(payload, list) else []


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m cdlab.report",
        description="Regenerate the README results block from runs/ artifacts.",
    )
    ap.add_argument("--runs", default="runs", help="directory holding runs/<model>/")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--figures", default=None, help="directory for the generated figures, e.g. docs/")
    ap.add_argument("--marker", default=DEFAULT_MARKER)
    ap.add_argument("--split", default=HEADLINE_SPLIT, help="headline split (falls back to any split present)")
    ap.add_argument("--n-boot", type=int, default=0,
                    help="bootstrap replicates for the AP50 CI; 0 uses runs/uncertainty.json only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="override the device string in the footer")
    ap.add_argument("--torch-version", default=None)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--date", default=None, help="ISO timestamp for the footer; defaults to now")
    ap.add_argument("--strict", action="store_true", help="exit non-zero on any consistency problem")
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if the README is stale")
    args = ap.parse_args(argv)

    runs_dir = Path(args.runs)
    runs = discover_runs(runs_dir)
    if not runs:
        print(f"no runs found under {runs_dir}/ -- nothing to generate")
        return 1

    cfg = load_config(runs_dir)

    # If nothing was evaluated on the requested split (nb02/nb03 currently only
    # write the valid split), report the split that exists and say so, rather
    # than emitting a table of em dashes labelled "test".
    split = args.split
    requested_split = args.split
    present = {s for r in runs for s in r.metrics}
    if split not in present and present:
        split = SELECTION_SPLIT if SELECTION_SPLIT in present else sorted(present)[0]
        print(f"warning: no '{args.split}' metrics found; reporting split '{split}' instead")
        if split == SELECTION_SPLIT:
            # The stdout warning dies with the terminal; the README outlives it.
            # `render_report` puts the disclosure in the block itself.
            print("warning: 'valid' is the model-SELECTION split -- the generated block is "
                  "labelled as an optimistically biased estimate, not a held-out benchmark")
    # None drops the column entirely rather than printing the headline numbers
    # a second time under a different heading.
    selection_split = SELECTION_SPLIT if SELECTION_SPLIT != split else None

    problems = check_consistency(runs, split=split)
    for p in problems:
        print(f"consistency: {p}")
    if problems and args.strict:
        return 2

    intervals = load_uncertainty(runs_dir, split=split)
    boot = None
    if args.n_boot > 0:
        gt = _gt_json_for(cfg, split)
        by_name = {r.name: r for r in runs}
        preds = {r.name: _load_predictions(r) for r in runs}
        preds = {k: v for k, v in preds.items() if v}
        # A run with no metrics.json for this split has nothing to reconcile the
        # interval against, and predictions.json carries no split tag -- so its
        # interval could silently be a different split's. Drop it.
        untagged = [k for k in preds if by_name[k].metric("AP50", split) is None]
        for k in untagged:
            print(f"bootstrap: skipping {k} -- no metrics for split '{split}' to check its "
                  "predictions.json against (predictions.json carries no split tag)")
            preds.pop(k)
        if gt is not None and gt.exists():
            for name in list(preds):
                for problem in predictions_match_split(preds[name], gt, name):
                    print(f"bootstrap: {problem}")
                    preds.pop(name, None)
        if gt is None or not gt.exists() or not preds:
            print("bootstrap skipped: need runs/config.json splits and at least one predictions.json")
        else:
            boot = bootstrap_ap50(gt, preds, n_boot=args.n_boot, seed=args.seed, split=split)
            for name in boot.samples:
                iv = boot.interval(name)
                # A freshly computed interval is authoritative: overwrite, and
                # drop the stored one even when the fresh one is unusable. An
                # on-disk uncertainty.json must never outlive the run it describes.
                intervals.pop(name, None)
                if iv is not None:
                    # name the artifact the interval was computed FROM, so the
                    # footer can say it: "bootstrap" alone does not tell a
                    # reader which predictions file or which GT split it used.
                    run = by_name.get(name)
                    src = run.predictions if run is not None else None
                    iv.source = (f"{src.as_posix()} vs {Path(gt).as_posix()} (split '{split}')"
                                 if src is not None else f"bootstrap on split '{split}'")
                    intervals[name] = iv
            if not args.check:
                (runs_dir / "uncertainty.json").write_text(json.dumps(boot.to_json(), indent=2))
                print(f"wrote {runs_dir / 'uncertainty.json'} ({args.n_boot} replicates, seed {args.seed})")

    intervals, stale = reconcile_intervals(runs, intervals, split)
    for p in stale:
        print(f"consistency: {p}")
    if stale and args.strict:
        return 2

    figure_paths: list[str] = []
    figure_notes: list[str] = []
    if args.figures:
        readme_dir = Path(args.readme).resolve().parent
        for p in make_figures(runs, args.figures, split=split, dry_run=args.check,
                              notes=figure_notes):
            try:
                figure_paths.append(p.resolve().relative_to(readme_dir).as_posix())
            except ValueError:
                figure_paths.append(p.as_posix())
        if not args.check:
            print(f"wrote {len(figure_paths)} figure(s) to {args.figures}")

    if args.date is None:
        from datetime import datetime, timezone

        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    else:
        generated_at = args.date

    device = args.device or next((r.device for r in runs if r.device), "unspecified")
    if args.torch_version:
        torch_version = args.torch_version
    else:
        import torch

        torch_version = torch.__version__
    resolution = args.resolution or (
        f"short side {cfg['short_side']}" if cfg.get("short_side") else "per-model, see column 3"
    )

    block = render_report(
        runs,
        device=device,
        torch_version=torch_version,
        resolution=resolution,
        generated_at=generated_at,
        split=split,
        selection_split=selection_split,
        intervals=intervals,
        support=_support_counts(cfg, SELECTION_SPLIT),
        figures=figure_paths,
        runs_dir=runs_dir.as_posix(),
        boot=boot,
        requested_split=requested_split,
        figure_notes=figure_notes,
    )

    if args.check:
        readme = Path(args.readme)
        text = readme.read_text() if readme.exists() else ""
        start, end = f"<!-- {args.marker}:START -->", f"<!-- {args.marker}:END -->"
        current = ""
        m = re.search(re.escape(start) + r"(.*?)" + re.escape(end), text, re.DOTALL)
        if m:
            current = m.group(1).strip()
        if current != block.strip():
            print(f"{readme} is stale -- run without --check to regenerate")
            return 1
        print(f"{readme} is up to date")
        return 0

    changed = inject_into_readme(args.readme, block, marker=args.marker)
    print(f"{args.readme}: {'updated' if changed else 'already up to date'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
