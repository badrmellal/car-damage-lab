# %% [markdown]
# # 01b - Is this taxonomy measurable, and is COCO mAP the right instrument?
#
# This notebook sits between **01 (data)** and **02 (DETR)** because everything
# it asks is cheaper to answer *before* the GPU runs than after. Nothing here
# needs a model, a checkpoint, or a prediction file. It reads the ground truth
# and arithmetic only.
#
# Two decisions come out of it, and both are usually made by vibes:
#
# 1. **Is the fine-grained taxonomy viable at all?** A class you cannot measure
#    is a class you cannot claim. If a class has 14 val instances, its AP is a
#    coin flip, and because COCO mAP is an *unweighted mean over classes*, that
#    coin flip is in your headline number with the same weight as the class with
#    205 (`front-bumper-dent`, the actual val maximum -- the "800" an earlier
#    revision used here was that class's *train* count leaking into a sentence
#    about val instances). The question "should I merge my rare classes into a
#    parent class" is answerable from the label file, today.
#
# 2. **Is COCO mAP the right instrument for these objects?** COCO's size buckets
#    are absolute pixel areas (32², 96²) and IoU is unforgiving to elongated
#    boxes. Both of those are *assumptions about the object distribution*, and
#    this dataset's distribution can be checked against them directly.
#
# The output is a written-down decision, not a metric. `cdlab.smallclass`
# implements the metrics; this notebook tells you which of them you are entitled
# to report and why.
#
# > **Measured premise, before any argument.** This export is uniformly
# > **640×640**: exactly one distinct `(width, height)` in every split —
# > 15,166 train / 773 valid / 387 test images — because Roboflow's own
# > `README.roboflow.txt` records `Resize to 640x640 (Stretch)`. Two consequences
# > run through everything below.
# >
# > 1. The generic "COCO's absolute area buckets really measure capture
# >    resolution" complaint **does not apply here**, and this notebook does not
# >    make it. Relative area is absolute area / 640², so the two bucketings are
# >    the same numbers rescaled and COCO's cuts are perfectly well defined.
# >    §3 measures what is actually wrong with them instead, which is worse.
# > 2. 640 is a **ceiling**, not a taste: the pixels were already thrown away by
# >    Roboflow, so training above it upsamples and only spends compute. That
# >    also makes the input resolution *controllable* across DETR / RF-DETR /
# >    YOLO rather than a confound — see §3.

# %%
import sys, json, math
from pathlib import Path
from collections import Counter

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

from cdlab import coco as C, viz as V
from cdlab import smallclass as S   # the metrics this notebook decides between

cfg = json.loads((ROOT / "runs" / "config.json").read_text())
CLASS_NAMES = cfg["class_names"]
SHORT_SIDE, MAX_SIZE = cfg["short_side"], cfg["max_size"]

maps = C.LabelMaps(
    names=CLASS_NAMES,
    cat_to_contiguous={int(k): v for k, v in cfg["cat_to_contiguous"].items()},
    contiguous_to_cat={int(k): v for k, v in cfg["contiguous_to_cat"].items()},
    dropped=[],
)

SPLITS = {s: C.load_coco(cfg["splits"][s]["annotations"]) for s in ("train", "valid", "test")}
train_coco, val_coco, test_coco = SPLITS["train"], SPLITS["valid"], SPLITS["test"]
stats_train = C.dataset_stats(train_coco, maps)
stats_val = C.dataset_stats(val_coco, maps)

print(train_coco)
print(val_coco)
print(f"\n{len(CLASS_NAMES)} classes: {CLASS_NAMES}")
print(f"protocol resize: short_side={SHORT_SIDE} max_size={MAX_SIZE}")

# The one load-bearing image-geometry check in this notebook, run on every split
# rather than asserted in prose: §3, §4 and §5 all assume a single native size,
# so if a future export stops being uniform this cell fails instead of quietly
# turning the arguments below into the wrong ones.
IMG_SIZES = {s: Counter((im["width"], im["height"]) for im in c.images.values())
             for s, c in SPLITS.items()}
print()
for s, sz in IMG_SIZES.items():
    print(f"{s:>6}: {sum(sz.values()):>6} images | distinct (width,height): {len(sz)} | "
          + ", ".join(f"{w}x{h} ({n})" for (w, h), n in sz.most_common(3)))
NATIVE = {wh for sz in IMG_SIZES.values() for wh in sz}
assert len(NATIVE) == 1, f"this notebook assumes one native image size, measured {NATIVE}"
(NATIVE_W, NATIVE_H), = NATIVE
NATIVE_SIDE = min(NATIVE_W, NATIVE_H)
print(f"native export size: {NATIVE_W}x{NATIVE_H} everywhere (Roboflow: 'Resize to 640x640 (Stretch)')")

# %% [markdown]
# `dataset_stats` returns the box geometry as flat lists. Build one
# array-of-boxes frame instead, so §3 and §4 read the boxes the evaluator reads
# and nothing is recomputed from a second definition later.
#
# `iw`/`ih` ride along per box purely for **portability** to a second export (the
# `dataset_key` in §5), not because they distinguish anything here: they are
# constant columns at 640, so every "relative to the image" column derived from
# them would be an absolute column divided by 640 — the same numbers under a
# less readable unit. None are kept.

# %%
def box_frame(coco: C.CocoData, maps: C.LabelMaps) -> dict[str, np.ndarray]:
    """Per-annotation geometry, keeping each box joined to its image size."""
    rows = {k: [] for k in ("w", "h", "iw", "ih", "cls")}
    for img_id, img in coco.images.items():
        for ann in coco.anns_by_image.get(img_id, []):
            cid = maps.cat_to_contiguous.get(ann["category_id"])
            if cid is None:                     # placeholder category
                continue
            _, _, w, h = ann["bbox"]
            rows["w"].append(max(float(w), 1e-6))
            rows["h"].append(max(float(h), 1e-6))
            rows["iw"].append(float(img["width"]))
            rows["ih"].append(float(img["height"]))
            rows["cls"].append(cid)
    f = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
    f["cls"] = f["cls"].astype(int)
    f["area"] = f["w"] * f["h"]
    f["min_side"] = np.minimum(f["w"], f["h"])
    f["max_side"] = np.maximum(f["w"], f["h"])
    f["log_ar"] = np.log2(f["w"] / f["h"])
    return f


BOX = box_frame(val_coco, maps)
BOX_TRAIN = box_frame(train_coco, maps)
print(f"val boxes: {len(BOX['w'])}   train boxes: {len(BOX_TRAIN['w'])}")

# %% [markdown]
# ## 1. Statistical power per class: how wide is the interval you are about to
# quote?
#
# The complaint "per-class AP is dominated by sampling noise below ~25
# instances" is usually asserted. It is measurable, and measuring it is worth
# ten minutes because it converts a taste argument into a number you can put in
# a table.
#
# The mechanism: AP for a class is computed from that class's ground-truth
# instances. Which instances landed in the val split is a random draw. Resample
# them and the AP moves. That movement is the interval — and it exists even for
# a *perfectly reproducible* model, because it is a property of the split, not
# of the training run.
#
# We simulate it directly rather than quoting a formula, because the AP
# statistic is not a mean and its interval is not `1.96·√(p(1−p)/n)`. The
# simulation below is deliberately **optimistic**: the detector's score
# distribution is held fixed, every detection is either a clean hit or a clean
# miss, and there is no localisation noise at all. Whatever width comes out is
# therefore a *floor* on the real per-class AP interval.

# %%
REC_THRS = np.linspace(0, 1, 101)


def ap50_from_matches(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    """pycocotools' exact AP recipe on a flat (score, tp/fp) list.

    Global score sort -> cumulative tp/fp -> backward precision envelope ->
    sample onto the 101-point recall grid -> mean. Same code path the real
    metric uses, so the simulated interval is an interval on the real statistic
    and not on some proxy.
    """
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = np.cumsum(is_tp[order]).astype(float)
    fp = np.cumsum(1.0 - is_tp[order])
    rc = tp / n_gt
    pr = tp / (tp + fp + np.spacing(1))
    for i in range(len(pr) - 1, 0, -1):          # monotone envelope, in place
        if pr[i] > pr[i - 1]:
            pr[i - 1] = pr[i]
    idx = np.searchsorted(rc, REC_THRS, side="left")
    q = np.zeros(len(REC_THRS))
    ok = idx < len(pr)
    q[ok] = pr[idx[ok]]
    return float(q.mean())


def simulate_ap50_ci(n_gt: int, *, recall: float = 0.6, fp_per_gt: float = 1.0,
                     B: int = 250, rng=None, level: float = 0.95) -> tuple[float, float]:
    """Bootstrap half-width of AP50 for one class with `n_gt` val instances.

    Model: each GT instance is found with probability `recall` and, if found,
    carries a high-ish score; a pool of false positives carries lower scores.
    Bootstrap resamples the GT instances (and the FP pool) with replacement --
    i.e. it asks "what if a different sample of this class had landed in val".
    """
    rng = np.random.default_rng() if rng is None else rng
    hit = rng.random(n_gt) < recall
    tp_scores = rng.beta(5, 2, n_gt)
    n_fp = max(int(round(fp_per_gt * n_gt)), 1)
    fp_scores = rng.beta(2, 5, n_fp)

    reps = np.empty(B)
    for b in range(B):
        gi = rng.integers(0, n_gt, n_gt)
        fi = rng.integers(0, n_fp, n_fp)
        found = hit[gi]
        s = np.concatenate([tp_scores[gi][found], fp_scores[fi]])
        t = np.concatenate([np.ones(int(found.sum())), np.zeros(n_fp)])
        reps[b] = ap50_from_matches(s, t, n_gt)
    lo, hi = np.percentile(reps, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float((hi - lo) / 2), float(reps.mean())


N_GRID = np.array([5, 8, 12, 20, 32, 50, 80, 128, 200, 320, 500, 800])
N_DRAWS = 6          # independent detectors per n, so one lucky draw can't set the curve

halfwidths = np.zeros(len(N_GRID))
rng = np.random.default_rng(0)
for i, n in enumerate(N_GRID):
    halfwidths[i] = np.mean([simulate_ap50_ci(int(n), rng=rng)[0] for _ in range(N_DRAWS)])

for n, h in zip(N_GRID, halfwidths):
    print(f"n={n:>4}   95% CI half-width on that class's AP50 ~ +/-{h:.3f}")


def ci_halfwidth_at(n) -> np.ndarray:
    """Interpolate the simulated power curve at arbitrary support counts."""
    n = np.atleast_1d(np.asarray(n, dtype=float))
    out = np.interp(np.log(np.clip(n, 1, None)), np.log(N_GRID), halfwidths)
    return np.where(n < 1, np.nan, out)


# The gate: two marginal 95% intervals of half-width h stop overlapping only
# once the gap between them exceeds ~2h. "I want to be able to see a 10-point
# AP50 difference on this class" therefore means h <= 0.05; "a 20-point
# difference" means h <= 0.10. We use the looser of the two as the gate and
# print both, because pretending the strict one is affordable here would be
# theatre.
GATE_H = 0.10          # half-width above this -> the class cannot rank models
GATE_H_STRICT = 0.05

# %% [markdown]
# Now join the simulated power curve onto the actual per-class support. The
# train column is here too, and it is a *different* quantity: train support is
# how much supervision the class got (LVIS's notion of rare/common/frequent),
# val support is how noisy the estimator is. Both are real, they are not
# interchangeable, and a class can be fine on one and hopeless on the other.

# %%
n_train = np.array([stats_train["per_class"].get(c, 0) for c in CLASS_NAMES], float)
n_val = np.array([stats_val["per_class"].get(c, 0) for c in CLASS_NAMES], float)
h_val = ci_halfwidth_at(n_val)

order = np.argsort(-n_val)
print(f"{'class':<26}{'n_train':>9}{'n_val':>8}{'AP50 +/-':>11}   verdict")
print("-" * 78)
for i in order:
    if n_val[i] == 0:
        verdict = "NOT SCORED (0 val instances)"
    elif h_val[i] > GATE_H:
        verdict = "CANNOT RANK MODELS"
    elif h_val[i] > GATE_H_STRICT:
        verdict = "ranks only >20pt gaps"
    else:
        verdict = "usable"
    print(f"{CLASS_NAMES[i]:<26}{int(n_train[i]):>9}{int(n_val[i]):>8}"
          f"{h_val[i]:>10.3f}   {verdict}")

n_dead = int(((n_val > 0) & (h_val > GATE_H)).sum())
n_zero = int((n_val == 0).sum())
print(f"\n{n_dead}/{len(CLASS_NAMES)} classes cannot rank models at all "
      f"(95% CI half-width > {GATE_H:.2f}); {n_zero} have no val instances.")
print(f"macro AP50 averages all of them with equal weight.")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

ax = axes[0]
ax.plot(N_GRID, halfwidths, "-o", color=V.class_color(0), lw=1.8, ms=4,
        label="simulated (optimistic) floor")
ax.axhline(GATE_H, color="#C44E52", ls="--", lw=1, label=f"gate: +/-{GATE_H} (sees a 20pt gap)")
ax.axhline(GATE_H_STRICT, color="#C44E52", ls=":", lw=1, label=f"+/-{GATE_H_STRICT} (sees a 10pt gap)")
ax.axvline(25, color="#8C8C8C", lw=1)
ax.text(25, ax.get_ylim()[1] * 0.92, " report.py's\n 25-instance gate", fontsize=7, color="#8C8C8C")
for i in np.argsort(-n_val)[:len(CLASS_NAMES)]:
    if n_val[i] == 0:
        continue
    ax.plot([n_val[i]], [h_val[i]], "s", color=V.class_color(3), ms=6, zorder=5)
    ax.annotate(CLASS_NAMES[i], (n_val[i], h_val[i]), fontsize=6.5,
                textcoords="offset points", xytext=(5, 4))
ax.set_xscale("log")
ax.set_xlabel("val instances in the class (log)")
ax.set_ylabel("95% CI half-width on that class's AP50")
ax.set_title("statistical power per class (squares = this dataset)")
ax.grid(alpha=0.25)
ax.legend(fontsize=7)

ax = axes[1]
y = np.arange(len(CLASS_NAMES))[::-1]
cols = ["#C44E52" if (n_val[i] == 0 or h_val[i] > GATE_H) else V.class_color(2)
        for i in order]
ax.barh(y, n_val[order], color=cols)
ax.set_yticks(y)
ax.set_yticklabels([CLASS_NAMES[i] for i in order], fontsize=8)
ax.axvline(25, color="k", ls="--", lw=1)
ax.text(25, y.max() + 0.4, " n=25", fontsize=7)
for yy, i in zip(y, order):
    ax.text(n_val[i], yy, f"  {int(n_val[i])}  (+/-{h_val[i]:.2f})", va="center", fontsize=7)
ax.set_xlabel("val instances")
ax.set_title("val support -- red = cannot rank models")
fig.suptitle("Problem (A): low-support classes", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# **How to read this.** The left panel is the honest version of the "25
# instances" folk rule: the interval is not a step function, it is a smooth
# curve, and ~25 instances lands somewhere around ±0.15–0.25 on AP50 — i.e. a
# class whose AP could be 0.25 or 0.65 and you could not tell. The squares show
# where this dataset's classes actually sit.
#
# Three caveats, all of which cut in the honest direction:
#
# * This is a **floor**. Real AP intervals are wider because real detections are
#   partially-localised, class-confusable and score-correlated.
# * It is an interval on a **single model's** AP. The paired bootstrap in
#   BENCHMARK §3.2 scores both models on the *same* resampled images, so shared
#   "this image is hard" variance cancels and the interval on the **delta** is
#   narrower than these marginal intervals. The gate above therefore governs
#   *quoting a class's AP*, not every possible comparison. Read the paired
#   interval before concluding a specific pair is unresolvable.
# * The interval says nothing about bias. A leaked near-duplicate (§3.1) moves
#   the centre, not the width, and no amount of bootstrap fixes it.

# %% [markdown]
# ## 2. The taxonomy-collapse experiment: what does merging buy?
#
# The fine-grained taxonomy is a *choice*, and this is the cell where it gets
# priced. Collapsing the rare tail into a parent class trades information you
# might want for instances you definitely need. The trade is quantified by
# re-reading the power curve at the merged counts.
#
# Two collapse schemes, because they answer different questions:
#
# * **frequency tail** — keep the top-K classes by val support, merge everything
#   else into `other_damage`. Mechanical, and it tells you where the knee is.
# * **semantic parents** — merge by what the class *is* (scratch-like,
#   dent-like, glass, lamp, ...). This is the one you would actually ship,
#   because `other_damage` is not a label a claims adjuster can act on.
#
# What merging does **not** buy: it does not make the model better, and it does
# not make the pooled/class-agnostic number move at all — pooling is already
# class-blind. It buys **measurability of the per-class numbers**, and it costs
# the ability to make a claim about the merged classes separately.

# %%
def merged_counts(counts: np.ndarray, names: list[str], keep_idx: list[int],
                  other: str = "other_damage") -> dict[str, float]:
    out = {names[i]: counts[i] for i in keep_idx}
    rest = float(sum(counts[i] for i in range(len(names)) if i not in keep_idx))
    if rest > 0:
        out[other] = rest
    return out


def collapse_summary(counts_by_name: dict[str, float]) -> dict:
    c = np.array(list(counts_by_name.values()), float)
    h = ci_halfwidth_at(c)              # nan <=> 0 val instances <=> no AP exists at all
    ok = np.isfinite(h)
    return {
        "k": len(c),
        # reduce over the SCORABLE classes only, otherwise one 0-instance class turns
        # the whole row into nan and the table stops saying anything
        "median_h": float(np.median(h[ok])) if ok.any() else float("nan"),
        "worst_h": float(np.max(h[ok])) if ok.any() else float("nan"),
        # a 0-instance class cannot rank models either. `nan > GATE_H` is False, so
        # counting only the finite ones would silently flatter every collapse scheme.
        "n_below_gate": int((~ok).sum() + (h[ok] > GATE_H).sum()),
        "n_unscored": int((~ok).sum()),
        "n_below_25": int((c < 25).sum()),
        "smallest": float(c.min()),
    }


rank = list(np.argsort(-n_val))
rows = []
# K = n-1 is skipped on purpose: merging exactly one class into `other_damage`
# renames it and changes nothing, so the row would duplicate the fine taxonomy.
for k in list(range(1, max(len(CLASS_NAMES) - 1, 1))) + [len(CLASS_NAMES)]:
    cb = merged_counts(n_val, CLASS_NAMES, rank[:k])
    rows.append(collapse_summary(cb) | {"K": k})

print(f"{'kept fine classes':>18}{'#classes':>10}{'median +/-':>12}{'worst +/-':>11}"
      f"{'# unrankable':>14}{'of those 0-val':>15}{'smallest n':>12}")
print("-" * 94)
for r in rows:
    print(f"{r['K']:>18}{r['k']:>10}{r['median_h']:>12.3f}{r['worst_h']:>11.3f}"
          f"{r['n_below_gate']:>14}{r['n_unscored']:>15}{int(r['smallest']):>12}")

# %%
# The semantic version. Keyword parents, matched against whatever this export
# actually calls its classes -- so it degrades to "other" rather than guessing.
PARENT_KEYWORDS = {
    "scratch":   ("scratch", "scrape", "scuff", "abrasion"),
    "dent":      ("dent", "ding", "crumple", "crush", "deform"),
    "crack":     ("crack", "chip", "split"),
    "glass":     ("glass", "windshield", "windscreen", "window", "shatter"),
    "lamp":      ("lamp", "light", "headlight", "taillight", "signal"),
    "detached":  ("detach", "missing", "torn", "tear", "fell", "loose"),
    "paint":     ("paint", "rust", "corros", "discolor", "discolour"),
    "tyre":      ("tyre", "tire", "wheel", "rim"),
}


def semantic_parent(name: str) -> str:
    low = name.lower()
    for parent, keys in PARENT_KEYWORDS.items():
        if any(k in low for k in keys):
            return parent
    return "other_damage"


sem = {}
for i, name in enumerate(CLASS_NAMES):
    sem.setdefault(semantic_parent(name), []).append(i)

print("semantic collapse (parent <- fine classes):")
sem_counts = {}
for parent, idxs in sorted(sem.items(), key=lambda kv: -sum(n_val[i] for i in kv[1])):
    nv = float(sum(n_val[i] for i in idxs))
    nt = float(sum(n_train[i] for i in idxs))
    sem_counts[parent] = nv
    print(f"  {parent:<14} n_val={int(nv):<6} n_train={int(nt):<6} "
          f"+/-{float(ci_halfwidth_at(nv)[0]):.3f}   <- {[CLASS_NAMES[i] for i in idxs]}")

fine_s = collapse_summary({n: v for n, v in zip(CLASS_NAMES, n_val)})
sem_s = collapse_summary(sem_counts)
pooled_h = float(ci_halfwidth_at(np.array([n_val.sum()]))[0])
print(f"\nfine-grained ({fine_s['k']} classes): median +/-{fine_s['median_h']:.3f}, "
      f"{fine_s['n_below_gate']} unrankable")
print(f"semantic     ({sem_s['k']} classes): median +/-{sem_s['median_h']:.3f}, "
      f"{sem_s['n_below_gate']} unrankable")
print(f"class-agnostic (1 class, {int(n_val.sum())} boxes): +/-{pooled_h:.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

ax = axes[0]
K = [r["K"] for r in rows]
ax.plot(K, [r["median_h"] for r in rows], "-o", ms=4, color=V.class_color(0), label="median class")
ax.plot(K, [r["worst_h"] for r in rows], "-o", ms=4, color=V.class_color(3), label="worst class")
ax.axhline(GATE_H, color="#C44E52", ls="--", lw=1)
ax.text(K[0], GATE_H, f" gate +/-{GATE_H}", fontsize=7, color="#C44E52", va="bottom")
ax.axhline(pooled_h, color="#55A868", ls="-.", lw=1)
ax.text(K[-1], pooled_h, f"class-agnostic +/-{pooled_h:.3f} ", fontsize=7,
        color="#55A868", ha="right", va="bottom")
ax.set_xlabel("fine classes kept (rest merged into other_damage)")
ax.set_ylabel("95% CI half-width on AP50")
ax.set_title("what collapsing the tail buys")
ax.grid(alpha=0.25)
ax.legend(fontsize=7)

ax = axes[1]
schemes = {
    f"fine ({fine_s['k']})": {n: v for n, v in zip(CLASS_NAMES, n_val)},
    f"semantic ({sem_s['k']})": sem_counts,
    "class-agnostic (1)": {"damage": float(n_val.sum())},
}
xpos = 0
ticks, labels = [], []
for si, (label, cb) in enumerate(schemes.items()):
    cs = np.array(list(cb.values()), float)
    hs = ci_halfwidth_at(cs)
    xs = xpos + np.arange(len(cs))
    # a 0-instance class has no interval at all: draw it as a zero-height RED bar
    # (unrankable), never as a missing bar, and never in the "inside the gate" colour
    cols = [("#C44E52" if (not np.isfinite(h)) or h > GATE_H else V.class_color(si)) for h in hs]
    hs = np.where(np.isfinite(hs), hs, 0.0)
    ax.bar(xs, hs, color=cols)
    for x, h, nm, c in zip(xs, hs, cb.keys(), cs):
        ax.text(x, h, f"{nm}\nn={int(c)}", fontsize=6, ha="center", va="bottom", rotation=90)
    ticks.append(xs.mean())
    labels.append(label)
    xpos += len(cs) + 1.5
ax.axhline(GATE_H, color="#C44E52", ls="--", lw=1)
ax.set_xticks(ticks)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, max(ax.get_ylim()[1] * 1.45, GATE_H * 1.6))
ax.set_ylabel("95% CI half-width on AP50")
ax.set_title("per-class intervals under three taxonomies (red = unrankable)")
fig.suptitle("Taxonomy collapse: priced from the label file, no GPU", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# **How to read this.** The left panel's knee is the honest answer to "how many
# classes can this dataset support". Left of the knee the worst-class interval
# is inside the gate and every per-class number you print means something; right
# of it you are printing decorations. The green line is the class-agnostic
# interval — the floor, and the reason the spec makes class-agnostic AP a
# headline number instead of a footnote.
#
# **The decision this cell forces.** If the semantic collapse leaves every
# parent inside the gate while the fine taxonomy leaves several classes outside
# it, you have three coherent options and one incoherent one:
#
# 1. **Train fine, report coarse.** Keep the fine head (it costs nothing and the
#    model may benefit from the extra supervision signal), but publish per-class
#    numbers only at the parent level, with the fine breakdown in an appendix
#    marked underpowered. This is usually the right call.
# 2. **Train coarse.** Simpler, and if the fine distinctions are also
#    ambiguous *to annotators* (§3.10 will tell you), the fine labels are noise
#    you are paying to fit.
# 3. **Keep fine and say so.** Publish the wide intervals, decline to rank, and
#    make the width itself the finding.
#
# The incoherent option is to keep the fine taxonomy, print macro mAP as the
# headline, and rank models on it. That is the thing this notebook exists to
# stop.

# %% [markdown]
# ## 3. COCO's size buckets: which of `APs` / `APm` / `APl` is even estimable?
#
# COCO calls a box `small` under 32² px, `medium` under 96², `large` above. At one
# native image size those cuts are perfectly well defined — absolute area is
# relative area times 640², so nothing about them "secretly measures resolution"
# and the usual complaint is not available. The real defect is measurable and
# much larger: **those two boundaries were calibrated on COCO's object-size
# distribution, and this dataset's boxes are nowhere near it.** Damage fills the
# frame in these photos; COCO's `small` was designed for a traffic light 40m away.
#
# So the question is not whether the buckets are the right *coordinate frame*. It
# is whether they contain enough boxes to estimate an AP at all. Count them.

# %%
sq = np.sqrt(BOX["area"])
coco_bucket = np.where(BOX["area"] < 32**2, 0, np.where(BOX["area"] < 96**2, 1, 2))
pops = np.bincount(coco_bucket, minlength=3)
n_box = len(sq)
print(f"{n_box} val boxes, all on {NATIVE_W}x{NATIVE_H} images")
for b, (nm, rng, apn) in enumerate([("small", "area < 32^2", "APs"),
                                    ("medium", "32^2 <= area < 96^2", "APm"),
                                    ("large", "area >= 96^2", "APl")]):
    n = int(pops[b])
    print(f"  COCO {nm:<7}({rng:<19}): {n:>5} boxes ({n / n_box:6.1%})  -> {apn} "
          + ("NOT ESTIMABLE" if n < 25 else "estimable"))
print(f"\nmin(w,h): median {np.median(BOX['min_side']):.1f}px on a {NATIVE_SIDE}px image "
      f"(= {np.median(BOX['min_side']) / NATIVE_SIDE:.0%} of the side), P1 "
      f"{np.percentile(BOX['min_side'], 1):.1f}px; only "
      f"{int((BOX['min_side'] < 32).sum())}/{n_box} boxes have a short side under 32px.")
print(f"So APs is computed from {pops[0]} box and APm from {pops[1]}. Neither is a measurement -- they are "
      "not noisy estimates of a size effect, they are arithmetic on a handful of boxes -- and with "
      f"{pops[2] / n_box:.1%} of the GT in one bucket, APl IS the AP. Quoting the APs/APm/APl triple on "
      "this dataset reports one number three times plus two coin flips.")

# %%
# The protocol resize, since a size-bucket claim is a claim about a coordinate
# frame. At one native size it is a single global factor for every image, so it
# cannot move any box between buckets: there is no "AP is computed in original
# coordinates but the model saw resized pixels" discrepancy here to correct for.
SCALE = min(SHORT_SIDE / NATIVE_SIDE, MAX_SIZE / max(NATIVE_W, NATIVE_H))
print(f"protocol resize: {NATIVE_W}x{NATIVE_H} -> {round(NATIVE_W * SCALE)}x{round(NATIVE_H * SCALE)}, "
      f"one factor {SCALE:.4f} for every image -> bucket membership is invariant by construction.")
print(f"short_side={SHORT_SIDE} = {SHORT_SIDE // 56}x56 satisfies RF-DETR's multiple-of-56 constraint at or "
      f"below the native {NATIVE_SIDE}, and the inputs are already square, so DETR (aspect-preserving), "
      "RF-DETR (square) and YOLO (letterbox, zero padding on a square) can be shown the SAME pixel count. "
      "Input resolution is a CONTROLLED variable in this benchmark, not an irreducible confound.")
print(f"{NATIVE_SIDE} is also a ceiling rather than a preference: Roboflow already downsampled to it, so "
      "training above it upsamples an interpolation and training below it discards real signal.")

# %%
# Percentile cuts, derived through `smallclass.surrogate_values` rather than from
# the local BOX frame, so the cuts frozen in §5 are byte-identical to the ones the
# evaluator will stratify on -- two implementations of "the same" surrogate is
# exactly how strata silently drift apart between a notebook figure and a metrics
# table. The axis is min(w,h) in export px: see §4 for why not area.
CUT_PCTS = (25, 50, 75)
sv = S.surrogate_values(val_coco, "min_side")
if len(sv) == len(BOX["min_side"]):
    assert np.allclose(np.sort(sv), np.sort(BOX["min_side"]), atol=1e-9)
else:
    print(f"note: smallclass sees {len(sv)} boxes, this notebook {len(BOX['min_side'])} "
          "-- the difference is annotations in categories build_label_maps dropped.")
cuts_px, _ = S.derive_cuts(sv, CUT_PCTS)
cuts_ar, _ = S.derive_cuts(S.surrogate_values(val_coco, "log_aspect"), CUT_PCTS)
print(f"\npercentile cuts on min_side = min(w,h), in export px:")
for p, c in zip(CUT_PCTS, cuts_px):
    print(f"  P{p}: {c:.1f}px  (= {c / NATIVE_SIDE:.0%} of the {NATIVE_SIDE}px image side)")
print("percentile cuts on log_aspect = |log2(w/h)|:")
for p, ca in zip(CUT_PCTS, cuts_ar):
    print(f"  P{p}: {ca:.3f}  (= a {2**ca:.1f}:1 box)")
strata_n = np.bincount(np.searchsorted(cuts_px, sv, side="right"), minlength=4)
print(f"min_side quartile strata hold {strata_n.tolist()} boxes -- four strata that exist, against COCO's "
      f"{pops.tolist()}.")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

ax = axes[0]
ax.hist(sq, bins=60, color=V.class_color(0), alpha=0.85)
for thr, lab, frac in [(32, "small|medium", 0.95), (96, "medium|large", 0.78)]:
    ax.axvline(thr, color="#C44E52", ls="--", lw=1)
    ax.text(thr, ax.get_ylim()[1] * frac, f" {lab}", fontsize=7, color="#C44E52")
ax.set_xlim(0, float(np.percentile(sq, 99)))
ax.set_xlabel(f"sqrt(box area) px, export coordinates ({NATIVE_W}x{NATIVE_H})")
ax.set_title(f"COCO's cuts sit in the left tail: {pops[2] / n_box:.0%} of boxes are 'large'")

ax = axes[1]
for b, nm in enumerate(["small", "medium", "large"]):
    m = coco_bucket == b
    if m.sum():
        ax.scatter(sq[m], BOX["min_side"][m], s=9, alpha=0.55,
                   color=V.class_color(b), label=f"COCO {nm} (n={int(m.sum())})")
for c, p in zip(cuts_px, CUT_PCTS):
    ax.axhline(c, color="#8C8C8C", lw=1, ls=":")
    ax.text(ax.get_xlim()[1], c, f" P{p}", fontsize=7, color="#8C8C8C", ha="right", va="bottom")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("sqrt(box area) px  -- the scalar COCO buckets on")
ax.set_ylabel("min(w,h) px  -- the scalar detectability follows")
ax.set_title("at equal area, aspect ratio alone moves a box vertically (see §4)")
ax.legend(fontsize=7)
ax.grid(alpha=0.2)
fig.suptitle("Problem (B1): COCO's absolute cuts are degenerate on these box sizes", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# **How to read this.** The left panel is the finding: COCO's two boundaries fall
# in the extreme left tail of this dataset's box-size distribution, so the
# `small`/`medium` buckets are populated by single-digit and low-double-digit box
# counts while everything else piles into `large`. `APs` and `APm` are therefore
# not "noisy" — they are unquotable, and any table that prints them invites a
# reader to interpret movement in a 1-box statistic. `APl` is the AP under a
# different name. That is the argument for percentile strata, and note that it
# never mentions resolution: the cuts are wrong because they were inherited from
# another domain's object distribution, not because pixels are ambiguous.
#
# The right panel is the second, independent reason the strata cut on
# **min(w, h)** rather than area. Both axes are px in the export frame, and at
# fixed area the only thing that can move a point vertically is aspect ratio — so
# the vertical spread is precisely what §4 is about. A 600×105 crease and a
# 251×251 dent have the same 63,000 px² of area and very different tolerance to
# displacement (35px vs 84px at IoU 0.5). Area cannot see that; the short side is
# what decides whether a box survives being localised.

# %% [markdown]
# ## 4. Aspect ratio, the IoU penalty it triggers, and how much slack these boxes
# actually have
#
# **Read this section as a general property of IoU, then as a measurement of how
# much of it applies here — the two answers are different.** The geometry below is
# exact and dataset-independent: it survives a uniform-640 export untouched
# because no image size appears in it, just the closed form of IoU under
# translation. Its *practical weight on this dataset* is limited, and the cells
# below measure that rather than assuming it: only **22.8%** of val boxes reach 2:1
# (the cell below prints it; 22.7% is the train figure, and this section is val),
# the median box short side is ~264 px on a 640 px image, and the classes whose
# names would justify the word "thin" (`front-bumper-scratch` 22 train boxes,
# `rear-bumper-scratch` 20, `doorouter-scratch` 9) are 51 annotations of 22,006, and
# zero of the 1,112 val boxes AP is actually computed on. These
# are panel-level labels — the box bounds the panel, not the damage mark — so what
# follows is the correct way to *bound* the label-noise question, not a
# description of the dataset's central difficulty. That is the class tail (§1).
#
# For two identical `w × h` boxes offset by `δ` along the **short** axis:
#
# ```
# intersection = w · (h − δ)
# union        = 2wh − w(h − δ) = w · (h + δ)
# IoU          = (h − δ) / (h + δ)          <- w cancels completely
# ```
#
# The width does not appear. Tolerance to displacement is set *entirely* by the
# short side, so a 600×105 crease and a 105×105 patch are equally fragile, while
# the 251×251 box of the crease's area is 2.4× more forgiving. Inverting it gives
# the number worth quoting:
#
# ```
# δ(τ) = h · (1 − τ) / (1 + τ)      δ(0.50) = h/3      δ(0.75) = h/7
# ```
#
# Two things to be honest about before reading the numbers, both of which cut
# against the usual telling of this argument:
#
# * `log2(w/h)` is aspect **in the export frame**, and Roboflow stretched every
#   image to a square independently, so it is not physical object aspect. That is
#   fine — the export frame is the frame AP is computed in, and it is the frame
#   the network is shown — but the prose below is about boxes, not about scratches.
# * The train split carries a 3× 90°-rotation augmentation (`none / cw / ccw`,
#   per Roboflow's README), which makes its *signed* `log2(w/h)` symmetric by
#   construction. Val does not. The strata use `|log2(w/h)|`, which is
#   sign-invariant and therefore unaffected, but a train aspect histogram is not
#   evidence about the domain and is not presented as such.

# %%
log_ar = BOX["log_ar"]
thin_frac = float((np.abs(log_ar) >= 1).mean())
print(f"|log2(w/h)| >= 1 (a 2:1 box or thinner): {thin_frac:.1%} of val boxes")
print(f"|log2(w/h)| >= 2 (4:1 or thinner):       {float((np.abs(log_ar) >= 2).mean()):.1%}")
print(f"median aspect ratio (long/short): {np.median(BOX['max_side'] / BOX['min_side']):.2f}")
print(f"signed log2(w/h): val mean {log_ar.mean():+.4f} ({float((log_ar > 0).mean()):.1%} wider than tall) "
      f"vs train mean {BOX_TRAIN['log_ar'].mean():+.4f} "
      f"({float((BOX_TRAIN['log_ar'] > 0).mean()):.1%}) -- train's symmetry is the rotation "
      "augmentation, not the domain. |log2| strata are unaffected.")

A_MED = float(np.median(BOX["area"]))
print(f"\nmedian box area: {A_MED:.0f} px^2  (a square of that area is "
      f"{math.sqrt(A_MED):.1f}px on a side)")

# x range set from this dataset's own boxes, not a round number: the point is
# how much slack THESE objects have, and a fixed 0-30px axis flatters a dataset
# of large boxes and clips one of small boxes.
DELTA_MAX = float(max(8.0, 0.6 * np.median(BOX["min_side"])))
delta = np.linspace(0, DELTA_MAX, 400)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

ax = axes[0]
ax.hist(log_ar, bins=60, color=V.class_color(2))
for x in (-1, 1):
    ax.axvline(x, color="#C44E52", ls="--", lw=1)
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("log2(width / height)")
ax.set_title(f"aspect ratio: {thin_frac:.0%} of boxes are 2:1 or thinner")

ax = axes[1]
for i, r in enumerate([1, 2, 4, 8, 16]):
    h = math.sqrt(A_MED / r)          # equal area, aspect r  ->  w = sqrt(A*r)
    iou = np.clip((h - delta) / (h + delta), 0, 1)
    ax.plot(delta, iou, lw=1.8, color=V.class_color(i),
            label=f"{r}:1  ({math.sqrt(A_MED * r):.0f}x{h:.0f}px)")
for tau, ls in [(0.5, "--"), (0.75, ":")]:
    ax.axhline(tau, color="#C44E52", ls=ls, lw=1)
    ax.text(delta[-1], tau, f" IoU {tau} ", fontsize=7, color="#C44E52", ha="right", va="bottom")
ax.set_xlabel("box displacement along the short axis (px)")
ax.set_ylabel("IoU with the ground-truth box")
ax.set_title(f"equal area ({A_MED:.0f}px^2), different aspect ratios")
ax.legend(fontsize=7)
ax.grid(alpha=0.25)

ax = axes[2]
for tau, c, ls in [(0.5, V.class_color(0), "-"), (0.75, V.class_color(3), "-")]:
    tol = BOX["min_side"] * (1 - tau) / (1 + tau)
    xs = np.sort(tol)
    ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), lw=1.8, color=c, ls=ls,
            label=f"IoU {tau}: median tolerance {np.median(tol):.1f}px")
ax.set_xlim(0, float(np.percentile(BOX["min_side"] / 3, 95)))
ax.set_xlabel("displacement each real GT box tolerates (px)")
ax.set_ylabel("fraction of val boxes at or below")
ax.set_title("how much slack this dataset's boxes actually have")
ax.legend(fontsize=7)
ax.grid(alpha=0.25)
fig.suptitle("Problem (B2): IoU is a short-side test -- measure whether it binds", fontsize=11)
fig.tight_layout()
plt.show()

# The number the jitter argument turns on. It is not asserted against an assumed
# 1-4px annotator band drawn as a sliver on a 166px axis -- that reads as
# fragility while showing slack. It is quantified against it.
TOL = {}
for tau in (0.5, 0.75):
    tol = TOL[tau] = BOX["min_side"] * (1 - tau) / (1 + tau)
    print(f"IoU {tau}: median box tolerates {np.median(tol):.1f}px of displacement, P5 box "
          f"{np.percentile(tol, 5):.1f}px; {float((tol < 4).mean()):.2%} of boxes tolerate under 4px, "
          f"{float((tol < 2).mean()):.2%} under 2px")
jitter_binds = float((TOL[0.75] < 4).mean())
print(f"\nVERDICT: at these box sizes IoU 0.75 still buys {np.median(TOL[0.75]):.0f}px of per-edge slack on "
      f"the median box and {np.percentile(TOL[0.75], 5):.0f}px on the 5th-percentile box, against a plausible "
      f"1-4px annotator jitter -- two orders of magnitude of headroom. Only {jitter_binds:.2%} of val boxes "
      "sit inside the band where label noise, not the model, sets the ceiling.\n"
      "So: AP75 IS interpretable on this dataset, and 'IoU is unforgiving to thin boxes' is a true statement "
      "about geometry that does NOT bind here. What survives is the RELATIVE claim -- tolerance scales with "
      f"the short side, and it varies {np.percentile(TOL[0.5], 95) / np.percentile(TOL[0.5], 5):.0f}x across "
      "this val set (P5 to P95) at one IoU threshold -- which is exactly why the strata cut on min(w,h) and "
      "why the sweep carries a px axis instead of arguing 0.5 vs 0.75 in the abstract.")

# %% [markdown]
# The mirror-image reading, which is why the answer is *not* simply "lower the
# threshold to 0.25". Scale a box concentrically by `k` on its thin axis and the
# intersection is the original box while the union is the scaled one, so
# `IoU = 1/k`. At IoU 0.25 a box **four times too tall** still matches. On this
# val set's 5th-percentile box (87px short side) that is a 350px box — wider than
# half the image — counted as a hit.
#
# So the low-IoU columns are *recall-oriented and box-quality-blind*, and they
# belong inside a sweep with that label on them — never as the headline. This
# is exactly why `cdlab.smallclass.iou_sweep` reports the whole surface with a
# pixel axis instead of arguing 0.5 versus 0.75 in the abstract.

# %%
k = np.linspace(1.0, 5.0, 200)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(k, 1 / k, lw=2, color=V.class_color(3))
for tau in (0.5, 0.25):
    ax.axhline(tau, color="#C44E52", ls="--", lw=1)
    ax.annotate(f"IoU {tau} accepts a box {1 / tau:.0f}x too tall",
                (1 / tau, tau), fontsize=8, textcoords="offset points", xytext=(6, 6))
ax.set_xlabel("over-extension factor k on the thin axis")
ax.set_ylabel("IoU")
ax.set_title("the cost of lowering the threshold: IoU = 1/k")
ax.grid(alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. The decision
#
# Everything above is computed from the label file. The cell below turns it into
# the list of metrics you are entitled to report, and checks that
# `cdlab.smallclass` is importable so notebooks 02–04 can call them.

# %%
decisions: list[str] = []

if n_dead:
    decisions.append(
        f"{n_dead}/{len(CLASS_NAMES)} classes cannot rank models -> macro AP50 is "
        "the WORST-behaved of the three headline numbers here. Demote it to third.")
if sem_s["n_below_gate"] < fine_s["n_below_gate"]:
    decisions.append(
        f"semantic collapse to {sem_s['k']} parents takes unrankable classes from "
        f"{fine_s['n_below_gate']} to {sem_s['n_below_gate']} -> report per-class AP at the "
        "PARENT level; the fine breakdown goes to an appendix marked underpowered.")
else:
    decisions.append(
        "semantic collapse does not reduce the number of unrankable classes -> "
        "the tail is not the problem, total val size is. Lead with class-agnostic AP.")
decisions.append(
    f"class-agnostic AP50 interval is +/-{pooled_h:.3f} against +/-{fine_s['median_h']:.3f} "
    "for the median class -> it is the number with the best variance properties in the repo.")
decisions.append(
    f"COCO's absolute buckets hold {pops.tolist()} of {n_box} val boxes -> APs rests on {pops[0]} box "
    f"and APm on {pops[1]}: DO NOT report the APs/APm/APl triple, and do not claim the reason is "
    "resolution (this export is one size). Report percentile strata on min_side in px "
    f"({', '.join(f'{c:.0f}' for c in cuts_px)}), which hold {strata_n.tolist()}.")
decisions.append(
    f"the protocol resize is a single {SCALE:.4f} factor on every image, so no box changes size bucket "
    f"between AP coordinates and network input, and short_side={SHORT_SIDE}={SHORT_SIDE // 56}x56 lets "
    "DETR/RF-DETR/YOLO see identical pixel counts -> input resolution is a controlled variable in the "
    "benchmark, not a confound to apologise for.")
decisions.append(
    f"{thin_frac:.0%} of val boxes are 2:1 or thinner (P75 aspect {2**cuts_ar[-1]:.1f}:1) -> log_aspect "
    f"strata and the px-tolerance axis are justified BY THE SPREAD ({np.percentile(TOL[0.5], 5):.0f}-"
    f"{np.percentile(TOL[0.5], 95):.0f}px of slack at IoU 0.5), not by fragility: the median box tolerates "
    f"{np.median(TOL[0.75]):.0f}px at IoU 0.75 and only {jitter_binds:.2%} of boxes fall inside a 4px "
    "jitter band, so AP75 IS interpretable here and label noise is not the binding ceiling.")

print("DECISIONS FROM THIS DATASET\n" + "=" * 70)
for i, d in enumerate(decisions, 1):
    print(f"{i}. {d}\n")

ENTRY_POINTS = ("load_gt", "build_eval", "VariantResult", "pooled_ap",
                "headline_variants", "shared_orders", "orders_provenance", "bootstrap_variant",
                "surrogate_values", "derive_cuts", "stratified_ap",
                "iou_sweep", "edge_tolerance_px",
                "collect_rankings", "kendall_tau_vs_reference",
                "sign_flip_fraction", "write_rankings")
missing = [n for n in ENTRY_POINTS if not hasattr(S, n)]
print("cdlab.smallclass entry points missing:", missing or "none -- all present")
assert not missing, missing          # a rename in smallclass.py must break here, not in notebook 04
print("None of them run here: they all take a predictions.json, which does not exist until "
      "notebook 02. This notebook is ground-truth arithmetic only.\n")

# Freeze the cuts and constants derived here so every model, every checkpoint and
# every variant is stratified on identical boundaries. Derived once, from val GT,
# in original coordinates -- never re-derived per model.
cfg["metric_choice"] = {
    "power_gate_halfwidth": GATE_H,
    "cut_percentiles": list(CUT_PCTS),
    # min_side in EXPORT px, not the min_side_rel of earlier revisions: at one native
    # image size the relative axis is this one divided by 640, so it partitions the GT
    # identically and only makes the frozen numbers unreadable. `bucket_migration_under
    # _resize` is gone with it -- a global resize factor cannot move a box between
    # buckets, so the only value it could hold is 0.
    "cuts": {"min_side": [float(c) for c in cuts_px],
             "log_aspect": [float(c) for c in cuts_ar]},
    "native_image_size": [int(NATIVE_W), int(NATIVE_H)],
    "uniform_image_size": True,          # asserted in the loading cell, on all three splits
    "protocol_resize_factor": float(SCALE),
    "coco_bucket_counts": {"small": int(pops[0]), "medium": int(pops[1]), "large": int(pops[2])},
    "thin_fraction": thin_frac,
    "semantic_parents": {p: [CLASS_NAMES[i] for i in idxs] for p, idxs in sem.items()},
    "unrankable_classes": [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))
                           if n_val[i] == 0 or h_val[i] > GATE_H],
}
# A dataset key, so a second dataset (CarDD) is a config entry and not a refactor.
cfg.setdefault("dataset_key", f"curacel-v{cfg.get('version', '?')}")
(ROOT / "runs" / "config.json").write_text(json.dumps(cfg, indent=2))
print(f"froze cuts into {ROOT / 'runs' / 'config.json'} -> config['metric_choice'], "
      f"dataset_key={cfg['dataset_key']!r}")

# %% [markdown]
# ### What to conclude, and what to therefore report
#
# The finding this notebook produces is not "COCO mAP is bad". It is narrower
# and more defensible: **at this dataset's support counts and box geometry,
# macro mAP is the highest-variance summary available, and its size buckets are
# not aligned with what makes these objects hard.** Both halves are measured
# above, from the labels, before a single GPU-hour.
#
# The reporting shape that follows, using `cdlab.smallclass`:
#
# | report | why, from the cells above |
# |---|---|
# | **`headline_variants(...)["class_agnostic"]`** — first | one class, every val box, the narrowest interval in the repo, and it answers the business question ("did you find the damage") with zero exposure to rare-class coin flips |
# | **`headline_variants(...)["pooled"]`** — second | class-correct matching, pooled ranking. The only number here that measures **cross-class score calibration**, which decides whether the single deployment threshold in §3.6 is even coherent |
# | **`headline_variants(...)["macro"]`** — third, with the support strip | this is COCO mAP. Printed for comparability, demoted because section 1 showed which classes make its whisker wide |
# | **`stratified_ap(axis="min_side")` and `axis="log_aspect"`** | replaces `APs/APm/APl`, which on this GT are 1 / 15 / 1096 boxes. Cuts are the px percentiles frozen into `config.json` above, printed as `value (Pxx)` so a reader sees they were derived. Class-agnostic by default — 22 classes × 4 strata over 1112 val boxes is ~13 boxes a cell, which is not a measurement. (`axis="min_side_rel"` exists and is correct in general, but at one native image size it is this axis over 640 and `smallclass` warns as much) |
# | **`iou_sweep(axis="log_aspect")` + `edge_tolerance_px(...)`** | replaces arguing about 0.5 vs 0.75. The px axis is what turns a generic monotone curve into a result — and here it says the thresholds are *not* binding (median slack 88px at IoU 0.5, 38px at 0.75), so the sweep is read for the spread across strata, not for a label-noise ceiling |
# | **per-class AP with support**, parents in the table, fine classes in an appendix | `report.py` already gates below 25 and prints bootstrap CIs. Do not duplicate it; feed it the parent taxonomy |
#
# And the limits, which go in the caption and not in a footnote:
#
# * **Stratum APs compare between models within a stratum, never between
#   strata.** To illustrate with two invented numbers — nothing here is measured,
#   no predictions exist yet at this point in the pipeline — an elongated-stratum
#   AP of 0.2 beside a square-stratum AP of 0.5 would *not* mean elongated boxes
#   are harder by 0.3. The strata have different prior detectability, different
#   GT counts and different class mixes, so the difference is not attributable.
#   (This is what Hoiem's normalized AP fixes; the fix carries a large
#   explanation burden, so state the limit instead of implementing it.)
# * **Whether a thin-stratum collapse is the model or the matcher is left
#   open.** The NWD-matched rescoring that would separate them was cut from
#   `cdlab.smallclass`: `C` is a free constant, so `AP_NWD − AP_IoU` is positive
#   by construction, and the C-sensitivity sweep that is its only empirical
#   control did not fit the module's line budget either. A number whose sole
#   validity check is unaffordable does not ship, and BENCHMARK.md never listed
#   it. `iou_sweep` + `edge_tolerance_px` still bound the *labels* side of that
#   question, which is the half this dataset can actually answer.

# %% [markdown]
# ### On publishing this
#
# The temptation after a notebook like this is to conclude that a new metric is
# the contribution. It is not, and the reason is worth stating plainly because
# it changes what you record over the next week.
#
# **A metric only earns publication if it RE-RANKS models.** A metric that
# orders the systems exactly as COCO mAP does is, at best, a cheaper way to
# compute the same conclusion. And **whether it re-ranks is unknowable from this
# notebook** — every number above is a property of the ground truth, and
# re-ranking is a property of the ground truth *and* a set of predictions that
# do not exist yet. Notebooks 02–04 produce them. Until then the honest position
# is that the outcome is open.
#
# There is a trap waiting on the other side of that run, and it is subtle: **a
# re-ranking that sits inside the confidence interval is not evidence that the
# new metric is better — it is evidence that both metrics are noise.** The claim
# has to be made in *paired* form on *shared* bootstrap replicates: compute the
# between-model delta under metric A and under metric B on the same resampled
# images, and ask whether the *sign* of the delta flips with high replicate
# fraction under B but not under A. That costs five lines if it is built in from
# the start and is unrecoverable afterwards.
#
# So: **stop designing the paper, execute the protocol, then read the rank
# table.** The things below are the ones that must be recorded *now*, because
# they are cheap today and impossible to reconstruct later.
#
# 1. **Save `predictions.json` at ≥ 4 checkpoints per model, not just `best`.**
#    Costs disk. Turns 3 models into 12+ rankable systems, which is the
#    difference between Kendall's τ being a measurement and being a coin flip.
#    **This is the only item that cannot be added later** — a discarded
#    checkpoint is gone.
# 2. **Persist `_precision` and `ev.evalImgs` per system.** `save_result` in
#    `cdlab/evaluate.py` currently drops `_precision`; add
#    `np.savez_compressed(runs/<m>/precision.npz, ...)` while you are editing
#    that file, not after. The pooled-AP path needs `evalImgs`.
# 3. **Freeze the bootstrap resample orders** (seed recorded in
#    `runs/uncertainty.json`) so every metric variant is scored on identical
#    replicates. Un-shared replicates make every sign-flip number meaningless.
# 4. **Make `runs/rankings.json` a first-class artifact from day one** — for
#    each variant, the ordering of every system plus the pairwise replicate
#    fraction. It is pure offline re-scoring, and it is the central table.
# 5. **Put a dataset key in `runs/config.json` now**, even if a second dataset
#    (CarDD is public, 4k images, 6 damage classes) never runs. Designing for
#    two datasets is ten minutes; retrofitting is a day. A finding that holds on
#    two damage datasets is a property of the domain; on one it is an
#    observation about one Roboflow export.
# 6. **Pre-register the decision rule in `BENCHMARK.md` before the numbers
#    exist.** Literally: *if Kendall's τ between the macro-AP50 ordering and
#    every variant ordering exceeds 0.9 across ≥ 12 systems, the conclusion is
#    that COCO mAP was adequate for this dataset and no metric contribution is
#    claimed.* Writing that sentence before you can see the answer costs nothing
#    and is the single least-imitable credibility signal available.
# 7. **Run the §3.10 re-annotation ceiling before training, not after.** An
#    afternoon — but §4 changed *what it is for*. Box jitter is measurably not the
#    binding constraint here (the median box tolerates ~38px of per-edge
#    displacement at IoU 0.75), so the ceiling is worth measuring for **class
#    agreement**, not localisation: whether the fine taxonomy is separable *by a
#    human*, which is a stronger version of the question section 2 answered
#    statistically.
#
# The honest negative result — "COCO mAP was adequate here" — is a good arXiv
# note and a bad conference submission, and knowing which one you have is the
# point of recording all seven items above.
#
# Next: **02_detr_pytorch** — train the thing, and save more checkpoints than
# feel necessary.
