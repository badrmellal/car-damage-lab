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
#    800 instances. The question "should I merge my rare classes into a parent
#    class" is answerable from the label file, today.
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
# > A note on honesty, because it decides how the last cell reads: several of
# > the arguments against COCO mAP are only true for *some* datasets. If this
# > export turns out to be uniformly 640×640 (Roboflow often resizes), the
# > relative-vs-absolute-area argument is void here and this notebook will say
# > so rather than repeating a complaint that does not apply.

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

train_coco = C.load_coco(cfg["splits"]["train"]["annotations"])
val_coco = C.load_coco(cfg["splits"]["valid"]["annotations"])
stats_train = C.dataset_stats(train_coco, maps)
stats_val = C.dataset_stats(val_coco, maps)

print(train_coco)
print(val_coco)
print(f"\n{len(CLASS_NAMES)} classes: {CLASS_NAMES}")
print(f"protocol resize: short_side={SHORT_SIDE} max_size={MAX_SIZE}")

# %% [markdown]
# `dataset_stats` returns the box geometry as flat lists, which loses the
# pairing between a box and the image it came from. Everything in sections 3
# and 4 needs that pairing (a 30px box in a 4000px photo and a 30px box in a
# 640px photo are not the same object), so build one array-of-boxes frame here
# and reuse it. One pass, no surprises later.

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
    f["img_diag"] = np.sqrt(f["iw"] * f["ih"])          # scale-free reference
    f["rel_area"] = f["area"] / (f["iw"] * f["ih"])
    f["rel_min_side"] = f["min_side"] / f["img_diag"]   # the surrogate in the spec
    f["log_ar"] = np.log2(f["w"] / f["h"])
    return f


BOX = box_frame(val_coco, maps)
BOX_TRAIN = box_frame(train_coco, maps)
IMG_SIZES = Counter((int(w), int(h)) for w, h in zip(BOX["iw"], BOX["ih"]))
print(f"val boxes: {len(BOX['w'])}   train boxes: {len(BOX_TRAIN['w'])}")
print(f"distinct val image sizes: {len(IMG_SIZES)} ->",
      ", ".join(f"{w}x{h} ({n} boxes)" for (w, h), n in IMG_SIZES.most_common(5)))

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
# ## 3. Relative vs absolute area: are COCO's size buckets even measuring size?
#
# COCO calls a box `small` under 32² px, `medium` under 96², `large` above.
# Those are **absolute pixel counts**, which only measure object size if every
# image has the same resolution and framing. On variable-resolution web-scraped
# photos they partly measure how far away the photographer stood and what the
# CDN resized to.
#
# But that critique is only *true* if this export actually has variable
# resolution — Roboflow frequently resizes everything to a fixed square. Check
# before complaining.

# %%
uniform = len(IMG_SIZES) == 1
print(f"distinct image sizes in val: {len(IMG_SIZES)}")
for (w, h), n in IMG_SIZES.most_common(6):
    print(f"  {w}x{h}: {n} boxes")

sq = np.sqrt(BOX["area"])
coco_bucket = np.where(BOX["area"] < 32**2, 0, np.where(BOX["area"] < 96**2, 1, 2))
print("\nCOCO buckets on the original coordinates:",
      dict(zip(["small", "medium", "large"], np.bincount(coco_bucket, minlength=3).tolist())))

# The same boxes as the model actually sees them: eval_transforms resizes the
# short side to SHORT_SIDE unless that pushes the long side past MAX_SIZE.
scale = np.minimum(SHORT_SIDE / np.minimum(BOX["iw"], BOX["ih"]),
                   MAX_SIZE / np.maximum(BOX["iw"], BOX["ih"]))
area_net = BOX["area"] * scale**2
net_bucket = np.where(area_net < 32**2, 0, np.where(area_net < 96**2, 1, 2))

mig = np.zeros((3, 3), int)
for a, b in zip(coco_bucket, net_bucket):
    mig[a, b] += 1
moved = int(mig.sum() - np.trace(mig))
print(f"\nsame boxes after the protocol resize (scale range "
      f"{scale.min():.2f}-{scale.max():.2f}):")
print("            ->small ->medium ->large")
for i, nm in enumerate(["small ", "medium", "large "]):
    print(f"  {nm}  " + "".join(f"{mig[i, j]:>9}" for j in range(3)))
print(f"{moved}/{len(coco_bucket)} boxes ({moved / max(len(coco_bucket), 1):.1%}) "
      f"change COCO bucket between the coordinates AP is computed in and the "
      f"pixels the model is shown.")

# Percentile cuts on the resolution-free surrogate. Derived through
# `smallclass.surrogate_values` rather than from the local BOX frame, so the cuts
# frozen below are byte-identical to the ones the evaluator will stratify on --
# two implementations of "the same" surrogate is exactly how strata silently
# drift apart between a notebook figure and a metrics table.
CUT_PCTS = (25, 50, 75)
sv_rel = S.surrogate_values(val_coco, "min_side_rel")
if len(sv_rel) == len(BOX["rel_min_side"]):
    assert np.allclose(np.sort(sv_rel), np.sort(BOX["rel_min_side"]), atol=1e-9)
else:
    print(f"note: smallclass sees {len(sv_rel)} boxes, this notebook {len(BOX['rel_min_side'])} "
          "-- the difference is annotations in categories build_label_maps dropped.")
cuts_rel, _ = S.derive_cuts(sv_rel, CUT_PCTS)
cuts_ar, _ = S.derive_cuts(S.surrogate_values(val_coco, "log_aspect"), CUT_PCTS)
cuts_px_at_median = np.array(cuts_rel) * np.median(BOX["img_diag"])
print(f"\npercentile cuts on min_side_rel = min(w,h)/sqrt(W*H):")
for p, cr, cp in zip(CUT_PCTS, cuts_rel, cuts_px_at_median):
    print(f"  P{p}: {cr:.4f}  (= {cp:.1f}px min side at the median image)")
print("percentile cuts on log_aspect = |log2(w/h)|:")
for p, ca in zip(CUT_PCTS, cuts_ar):
    print(f"  P{p}: {ca:.3f}  (= a {2**ca:.1f}:1 box)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

ax = axes[0]
ax.hist(sq, bins=60, color=V.class_color(0), alpha=0.85, label="original coordinates")
ax.hist(np.sqrt(area_net), bins=60, color=V.class_color(3), alpha=0.55,
        label=f"after resize to short_side={SHORT_SIDE}")
for thr, lab, frac in [(32, "small|medium", 0.95), (96, "medium|large", 0.78)]:
    ax.axvline(thr, color="#C44E52", ls="--", lw=1)
    ax.text(thr, ax.get_ylim()[1] * frac, f" {lab}", fontsize=7, color="#C44E52")
ax.set_xlim(0, float(np.percentile(sq, 99)))
ax.set_xlabel("sqrt(box area) px")
ax.set_title("COCO's absolute cuts, in two coordinate frames")
ax.legend(fontsize=7)

ax = axes[1]
for b, nm in enumerate(["small", "medium", "large"]):
    m = coco_bucket == b
    if m.sum():
        ax.scatter(sq[m], BOX["rel_min_side"][m], s=9, alpha=0.55,
                   color=V.class_color(b), label=f"COCO {nm} (n={int(m.sum())})")
for cr, p in zip(cuts_rel, CUT_PCTS):
    ax.axhline(cr, color="#8C8C8C", lw=1, ls=":")
    ax.text(ax.get_xlim()[1], cr, f" P{p}", fontsize=7, color="#8C8C8C", ha="right", va="bottom")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("sqrt(box area) px  -- what COCO buckets on")
ax.set_ylabel("min(w,h) / sqrt(W*H)  -- resolution-free")
ax.set_title("vertical spread inside one COCO bucket = the information it loses")
ax.legend(fontsize=7)
ax.grid(alpha=0.2)
fig.suptitle("Problem (B1): absolute vs relative size", fontsize=11)
fig.tight_layout()
plt.show()

spread = {}
for b, nm in enumerate(["small", "medium", "large"]):
    m = coco_bucket == b
    if m.sum() > 4:
        lo, hi = np.percentile(BOX["rel_min_side"][m], [10, 90])
        spread[nm] = (lo, hi, hi / max(lo, 1e-9))
        print(f"COCO '{nm}': relative min-side P10-P90 = {lo:.4f}-{hi:.4f} ({hi / max(lo, 1e-9):.1f}x range)")

if uniform:
    print("\nVERDICT: every image in this export is the same size, so the "
          "absolute-vs-relative critique DOES NOT apply to this dataset. Say so "
          "and drop it -- repeating a generic complaint that your own data "
          "refutes is the fastest way to lose a reviewer.")
else:
    print("\nVERDICT: image sizes vary, so COCO's absolute buckets partly encode "
          "capture resolution. Percentile cuts on rel_min_side are the fix, and "
          "they are derived from the GT above, not chosen.")

# %% [markdown]
# **How to read this.** The right panel is the whole argument in one picture:
# every point in a single colour is filed by COCO into the *same* size bucket,
# and the vertical spread inside that colour is object size information the
# bucket threw away. If the spread inside `medium` is a factor of several, then
# `APm` is averaging genuinely different regimes and its movement between models
# is not interpretable as "got better at medium objects".
#
# The migration matrix is the separate, sharper point, and it holds even at
# uniform resolution: **AP is computed in original coordinates, but the model
# saw resized pixels.** A box that COCO calls `medium` may be presented to the
# backbone at a scale where it lands under a stride-32 feature cell. Any
# size-bucket claim that ignores the resize is a claim about a coordinate frame
# nobody trained in.
#
# Note which axis the surrogate uses: **min(w, h)**, not area. Area is the wrong
# scalar for this dataset — a 400×8 scratch has the area of a 57×57 dent and
# none of its detectability. Min-side is what decides whether an object survives
# downsampling.

# %% [markdown]
# ## 4. Thinness, and the IoU penalty it triggers
#
# This is the strongest "COCO is the wrong instrument here" argument available,
# and it needs no model at all — just the closed form of IoU under translation.
#
# For two identical `w × h` boxes offset by `δ` along the **short** axis:
#
# ```
# intersection = w · (h − δ)
# union        = 2wh − w(h − δ) = w · (h + δ)
# IoU          = (h − δ) / (h + δ)          <- w cancels completely
# ```
#
# The width does not appear. A scratch's tolerance to displacement is set
# entirely by its *short* side, so a 400×8 scratch and an 8×8 speck are equally
# fragile, while the 57×57 dent of identical area is seven times more forgiving.
# Inverting it gives the number worth quoting:
#
# ```
# δ(τ) = h · (1 − τ) / (1 + τ)      δ(0.50) = h/3      δ(0.75) = h/7
# ```

# %%
log_ar = BOX["log_ar"]
thin_frac = float((np.abs(log_ar) >= 1).mean())
print(f"|log2(w/h)| >= 1 (a 2:1 box or thinner): {thin_frac:.1%} of val boxes")
print(f"|log2(w/h)| >= 2 (4:1 or thinner):       {float((np.abs(log_ar) >= 2).mean()):.1%}")
print(f"median aspect ratio (long/short): {np.median(BOX['max_side'] / BOX['min_side']):.2f}")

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
ax.axvspan(1.0, 4.0, color="#8C8C8C", alpha=0.25)
ax.text(4.4, 0.97, "assumed annotator jitter 1-4px\nMEASURE IT -- BENCHMARK 3.10",
        fontsize=6.5, color="#4a4a4a", va="top")
ax.set_xlim(0, float(np.percentile(BOX["min_side"] / 3, 95)))
ax.set_xlabel("displacement each real GT box tolerates (px)")
ax.set_ylabel("fraction of val boxes at or below")
ax.set_title("how much slack this dataset's boxes actually have")
ax.legend(fontsize=7)
ax.grid(alpha=0.25)
fig.suptitle("Problem (B2): IoU is a short-side test, and this dataset is thin", fontsize=11)
fig.tight_layout()
plt.show()

for tau in (0.5, 0.75):
    tol = BOX["min_side"] * (1 - tau) / (1 + tau)
    print(f"IoU {tau}: median box tolerates {np.median(tol):.2f}px of displacement; "
          f"{float((tol < 2).mean()):.1%} of boxes tolerate under 2px, "
          f"{float((tol < 4).mean()):.1%} under 4px")

# %% [markdown]
# The mirror-image reading, which is why the answer is *not* simply "lower the
# threshold to 0.25". Scale a box concentrically by `k` on its thin axis and the
# intersection is the original box while the union is the scaled one, so
# `IoU = 1/k`. At IoU 0.25 a box **four times too tall** still matches. On an
# 8px scratch that is a 32px box that has stopped localising anything.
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
moved_frac = moved / max(len(coco_bucket), 1)
if uniform:
    d = ("image sizes are uniform -> DO NOT claim absolute-area buckets encode capture "
         "resolution on this dataset. Keep percentile strata anyway (they are derived "
         "from this GT rather than inherited from COCO's object distribution)")
    d += (f", and keep the resize-migration point ({moved_frac:.0%} of boxes change bucket "
          "between AP coordinates and network input)." if moved
          else ". The protocol resize is a no-op here, so drop the migration argument too.")
    decisions.append(d)
else:
    decisions.append(
        f"image sizes vary ({len(IMG_SIZES)} distinct) and {moved_frac:.0%} of boxes "
        "change COCO bucket under the protocol resize -> report percentile strata on "
        "rel_min_side, not APs/APm/APl.")
decisions.append(
    f"{thin_frac:.0%} of val boxes are 2:1 or thinner and the median box tolerates "
    f"{np.median(BOX['min_side'] / 3):.1f}px at IoU 0.5 -> thinness strata and the pixel-tolerance "
    "axis are justified; a bare AP75 is not interpretable on this data.")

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
    "cuts": {"min_side_rel": [float(c) for c in cuts_rel],
             "log_aspect": [float(c) for c in cuts_ar]},
    "uniform_image_size": bool(uniform),
    "bucket_migration_under_resize": moved_frac,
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
# | **`stratified_ap(axis="min_side_rel")` and `axis="log_aspect"`** | replaces `APs/APm/APl`. Cuts are the percentiles frozen into `config.json` above, printed as `value (Pxx)` so a reader sees they were derived. Class-agnostic by default — 8 classes × 4 strata is ~14 boxes a cell, which is not a measurement |
# | **`iou_sweep(axis="log_aspect")` + `edge_tolerance_px(...)`** | replaces arguing about 0.5 vs 0.75. The pixel axis and the annotator-jitter band are what turn a generic monotone curve into a result |
# | **per-class AP with support**, parents in the table, fine classes in an appendix | `report.py` already gates below 25 and prints bootstrap CIs. Do not duplicate it; feed it the parent taxonomy |
#
# And the limits, which go in the caption and not in a footnote:
#
# * **Stratum APs compare between models within a stratum, never between
#   strata.** A thin-stratum AP of 0.2 and a thick-stratum AP of 0.5 do not mean
#   thin objects are harder by 0.3 — the strata have different prior
#   detectability. (This is what Hoiem's normalized AP fixes; the fix carries a
#   large explanation burden, so state the limit instead of implementing it.)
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
#    afternoon. Section 4's jitter band is a guess until it is measured, and if
#    the label ceiling is low it reframes everything downstream — including
#    whether the fine taxonomy is separable *by a human*, which is a stronger
#    version of the question section 2 answered statistically.
#
# The honest negative result — "COCO mAP was adequate here" — is a good arXiv
# note and a bad conference submission, and knowing which one you have is the
# point of recording all seven items above.
#
# Next: **02_detr_pytorch** — train the thing, and save more checkpoints than
# feel necessary.
