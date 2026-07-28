"""End-to-end smoke test of cdlab on a synthetic Roboflow-shaped COCO dataset.

No download, no API key, ~40s. Run it after touching anything in cdlab/:

    .venv/bin/python scripts/smoke_test.py

It verifies, among other things, that the hand-written Hungarian matcher and
set-prediction loss from notebook 02 agree exactly with HuggingFace's internal
implementation.
"""
import json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")

from cdlab import coco as C, dataset as D, viz as V, evaluate as E
from cdlab.device import check_env, seed_everything

seed_everything(0)
env = check_env()
print(env)
assert env.ok, "env broken"

root = Path(tempfile.mkdtemp()) / "ds"
CLASSES = ["dent", "scratch", "glass-shatter"]

def make_split(name, n_images):
    d = root / name
    d.mkdir(parents=True)
    images, anns = [], []
    aid = 1
    rng = np.random.default_rng(0)
    for i in range(n_images):
        w, h = int(rng.integers(400, 700)), int(rng.integers(300, 520))
        mode = "L" if i == 0 else "RGB"          # guard 1: grayscale image
        Image.fromarray(rng.integers(0, 255, (h, w), dtype=np.uint8)).convert(mode).save(d / f"im{i}.jpg")
        images.append({"id": i, "file_name": f"im{i}.jpg", "width": w, "height": h})
        if i == 1:
            continue                              # guard 2: image with no annotations
        for _ in range(int(rng.integers(1, 4))):
            bw, bh = float(rng.integers(20, 120)), float(rng.integers(20, 120))
            x, y = float(rng.integers(0, w - 20)), float(rng.integers(0, h - 20))
            anns.append({"id": aid, "image_id": i, "category_id": int(rng.integers(1, 4)),
                         "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
            aid += 1
        if i == 2:                                # guard 3 + 4: degenerate + out of bounds
            anns.append({"id": aid, "image_id": i, "category_id": 1,
                         "bbox": [10.0, 10.0, 0.0, 40.0], "area": 0, "iscrowd": 0}); aid += 1
            anns.append({"id": aid, "image_id": i, "category_id": 2,
                         "bbox": [w - 10.0, h - 10.0, 200.0, 200.0], "area": 4e4, "iscrowd": 0}); aid += 1
    cats = [{"id": 0, "name": "car-damage", "supercategory": "none"}]   # Roboflow placeholder
    cats += [{"id": i + 1, "name": n, "supercategory": "car-damage"} for i, n in enumerate(CLASSES)]
    (d / "_annotations.coco.json").write_text(json.dumps(
        {"images": images, "annotations": anns, "categories": cats}))

make_split("train", 12)
make_split("valid", 6)
print("synthetic dataset at", root)

# --- 1. coco.py ------------------------------------------------------------
splits = C.find_splits(root)
assert set(splits) == {"train", "valid"}, splits
tc = C.load_coco(splits["train"]["annotations"])
maps = C.build_label_maps(tc)
print(maps.summary())
assert maps.num_classes == 3, maps.num_classes
assert maps.dropped == [(0, "car-damage")], maps.dropped
assert maps.cat_to_contiguous == {1: 0, 2: 1, 3: 2}

stats = C.dataset_stats(tc, maps)
print("stats:", {k: stats[k] for k in ("n_images", "n_boxes", "empty_images", "size_split")})
problems = C.integrity_report(tc, splits["train"]["images"])
print("integrity:", problems)
assert any("width or height" in p for p in problems), "degenerate box not caught"

# --- 2. dataset.py ---------------------------------------------------------
ds = D.CocoDetection(splits["train"]["images"], splits["train"]["annotations"], maps,
                     transforms=D.train_transforms(320, 512))
img, tgt = ds[0]
print("sample0:", tuple(img.shape), img.dtype, {k: tuple(v.shape) for k, v in tgt.items()})
assert img.shape[0] == 3, "grayscale not converted"
assert tgt["boxes"].shape[-1] == 4

img1, tgt1 = ds[1]
assert tgt1["boxes"].shape == (0, 4), f"empty target wrong shape {tgt1['boxes'].shape}"
assert tgt1["labels"].shape == (0,)
print("empty-annotation image ok:", tgt1["boxes"].shape)

for i in range(len(ds)):
    _, t = ds[i]
    b = t["boxes"]
    if len(b):
        assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all(), f"degenerate survived at {i}"
print("no degenerate boxes survive transforms")

# transform correctness: BoundingBoxes wrapper moves with a flip
from torchvision.transforms import v2
raw = D.CocoDetection(splits["train"]["images"], splits["train"]["annotations"], maps)
im2, t2 = raw[2]
W = im2.shape[-1]
f_img, f_t = v2.RandomHorizontalFlip(p=1.0)(im2, {"boxes": t2["boxes"]})
exp_x1 = W - t2["boxes"][:, 2]
assert torch.allclose(f_t["boxes"][:, 0], exp_x1, atol=1e-4), "v2 did not flip boxes"
print("v2 + tv_tensors flips boxes correctly")

# --- 3. collate ------------------------------------------------------------
from torch.utils.data import DataLoader
loader = DataLoader(ds, 4, shuffle=False, collate_fn=D.collate_padded, num_workers=0)
pv, pm, tgs = next(iter(loader))
print("batch:", tuple(pv.shape), tuple(pm.shape), [tuple(t["boxes"].shape) for t in tgs])
assert all("size" in t for t in tgs), "collate_padded must record pre-pad size"
for i, t in enumerate(tgs):
    h, w = t["size"].tolist()
    assert pm[i, :h, :w].all() and pm[i].sum() == h * w, "mask does not match recorded size"
print("pixel_mask matches recorded pre-pad sizes")

# --- 4. viz ----------------------------------------------------------------
V.plot_dataset_stats(stats, "train")
V.show_samples(ds, n=4, ncols=2, class_names=maps.names)
V.show_augmentations(ds, 0, n=4, ncols=2, class_names=maps.names)
print("viz plots ok")

# --- 5. matcher + loss vs HuggingFace -------------------------------------
from transformers import DetrForObjectDetection
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou
import torch.nn.functional as F

DEVICE = torch.device("cpu")   # deterministic comparison
model = DetrForObjectDetection.from_pretrained(
    "facebook/detr-resnet-50", num_labels=maps.num_classes, ignore_mismatched_sizes=True).to(DEVICE).eval()
conf = model.config
print("loaded DETR:", E.count_params(model))


def to_detr_targets(targets, device):
    out = []
    for t in targets:
        h, w = t["size"].tolist()
        out.append({"labels": t["labels"].to(device),
                    "class_labels": t["labels"].to(device),
                    "boxes": D.boxes_to_cxcywh_normalized(t["boxes"].to(device), h, w)})
    return out


@torch.no_grad()
def hungarian_match(logits, pred_boxes, tn, cost_class=1.0, cost_bbox=5.0, cost_giou=2.0):
    B, Q = logits.shape[:2]
    out_prob = logits.flatten(0, 1).softmax(-1)
    out_bbox = pred_boxes.flatten(0, 1)
    tgt_ids = torch.cat([t["labels"] for t in tn])
    tgt_bbox = torch.cat([t["boxes"] for t in tn])
    if tgt_ids.numel() == 0:
        return [(torch.as_tensor([], dtype=torch.int64),) * 2] * B
    c_class = -out_prob[:, tgt_ids]
    c_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
    c_giou = -generalized_box_iou(D.cxcywh_to_xyxy(out_bbox), D.cxcywh_to_xyxy(tgt_bbox))
    Cm = (cost_class * c_class + cost_bbox * c_bbox + cost_giou * c_giou).view(B, Q, -1).cpu()
    sizes = [len(t["boxes"]) for t in tn]
    per_image = [c[i] for i, c in enumerate(Cm.split(sizes, -1))]
    return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in (linear_sum_assignment(c) for c in per_image)]


def detr_loss(logits, pred_boxes, tn, indices, num_classes, eos_coef=0.1,
              w_ce=1.0, w_bbox=5.0, w_giou=2.0):
    B, Q = logits.shape[:2]
    device = logits.device
    idx_b = torch.cat([torch.full_like(qi, b) for b, (qi, _) in enumerate(indices)]).to(device)
    idx_q = torch.cat([qi for qi, _ in indices]).to(device)
    tgt_cls = torch.cat([t["labels"][ti] for t, (_, ti) in zip(tn, indices)])
    target_classes = torch.full((B, Q), num_classes, dtype=torch.int64, device=device)
    target_classes[idx_b, idx_q] = tgt_cls.to(device)
    ew = torch.ones(num_classes + 1, device=device); ew[-1] = eos_coef
    loss_ce = F.cross_entropy(logits.transpose(1, 2), target_classes, ew)
    num_boxes = max(sum(len(t["labels"]) for t in tn), 1)
    src = pred_boxes[idx_b, idx_q]
    tgt = torch.cat([t["boxes"][ti] for t, (_, ti) in zip(tn, indices)]).to(device)
    loss_bbox = F.l1_loss(src, tgt, reduction="sum") / num_boxes
    giou = torch.diag(generalized_box_iou(D.cxcywh_to_xyxy(src), D.cxcywh_to_xyxy(tgt)))
    loss_giou = (1 - giou).sum() / num_boxes
    parts = {"loss_ce": loss_ce, "loss_bbox": loss_bbox, "loss_giou": loss_giou}
    return parts, w_ce * loss_ce + w_bbox * loss_bbox + w_giou * loss_giou


with torch.inference_mode():
    out = model(pixel_values=pv, pixel_mask=pm)
tn = to_detr_targets(tgs, DEVICE)
idx = hungarian_match(out.logits, out.pred_boxes, tn,
                      conf.class_cost, conf.bbox_cost, conf.giou_cost)
mine, mine_total = detr_loss(out.logits, out.pred_boxes, tn, idx, maps.num_classes,
                             conf.eos_coefficient, 1.0, conf.bbox_loss_coefficient,
                             conf.giou_loss_coefficient)
with torch.inference_mode():
    hf = model(pixel_values=pv, pixel_mask=pm,
               labels=[{"class_labels": t["class_labels"], "boxes": t["boxes"]} for t in tn])

print(f"\n{'term':<12}{'ours':>12}{'hf':>14}{'delta':>12}")
worst = 0.0
for k in ("loss_ce", "loss_bbox", "loss_giou"):
    a, b_ = float(mine[k]), float(hf.loss_dict[k])
    worst = max(worst, abs(a - b_))
    print(f"{k:<12}{a:>12.6f}{b_:>14.6f}{abs(a-b_):>12.2e}")
dt = abs(float(mine_total) - float(hf.loss))
print(f"{'total':<12}{float(mine_total):>12.6f}{float(hf.loss):>14.6f}{dt:>12.2e}")
assert worst < 1e-4 and dt < 1e-4, f"loss reimplementation disagrees with HF (max delta {max(worst, dt):.2e})"
print("MATCHER + LOSS MATCH HUGGINGFACE")

# --- 6. eval harness -------------------------------------------------------
vc = C.load_coco(splits["valid"]["annotations"])
acc = E.DetectionAccumulator(maps.contiguous_to_cat)
rng = np.random.default_rng(1)
for img_id in vc.image_ids:
    anns = vc.anns_by_image[img_id]
    for a in anns:                      # jittered GT -> should score high but not 1.0
        x, y, w, h = a["bbox"]
        j = rng.normal(0, 3, 4)
        acc.add(img_id, [[x + j[0], y + j[1], x + w + j[2], y + h + j[3]]],
                [0.9], [maps.cat_to_contiguous[a["category_id"]]])
    acc.add(img_id, [[5.0, 5.0, 40.0, 40.0]], [0.02], [0])   # low-conf false positive

res = E.evaluate("jittered-GT", acc, splits["valid"]["annotations"], maps.names, maps.contiguous_to_cat)
assert res.metrics["AP50"] > 0.7, f"harness broken, AP50={res.metrics['AP50']}"
rec, prec = res.pr_curve(0, iou=0.5)
print("PR curve points for class 0:", len(rec))

V.plot_pr_curves({"jittered-GT": res}, iou=0.5)
V.plot_model_comparison({"jittered-GT": res})
V.plot_latency_vs_accuracy([{"name": "x", "ms": 20, "AP50": res.metrics["AP50"], "params_m": 40}])
print("eval + comparison plots ok")

err = E.classify_errors(np.array([[0, 0, 50, 50]]), np.array([0]), np.array([0.9]),
                        np.array([[0, 0, 55, 55]]), np.array([0]))
print("error split:", err)
assert err["tp"] == 1 and err["miss"] == 0, err

# two detections on one GT -> one tp + one dupe, NOT two tps
err = E.classify_errors(np.array([[0, 0, 50, 50], [2, 2, 52, 52]]), np.array([0, 0]),
                        np.array([0.9, 0.6]), np.array([[0, 0, 55, 55]]), np.array([0]))
assert err == {"tp": 1, "dupe": 1, "cls": 0, "loc": 0, "bkg": 0, "miss": 0}, err
print("duplicate detection counted as dupe, not a second tp:", err)

# the claim must go to the HIGHER-scoring detection regardless of list order.
# both scores stay above the default score_thr=0.5, otherwise the low one is
# simply dropped and this tests nothing.
lo_first = E.classify_errors(np.array([[2, 2, 52, 52], [0, 0, 50, 50]]), np.array([0, 0]),
                             np.array([0.6, 0.9]), np.array([[0, 0, 55, 55]]), np.array([0]))
assert lo_first == err, f"score order not respected: {lo_first}"
print("score-descending claim order respected")

# wrong-class hit explains the GT (not a miss) but does not claim it:
# a later correct-class detection still scores a tp
err = E.classify_errors(np.array([[0, 0, 50, 50], [1, 1, 51, 51]]), np.array([1, 0]),
                        np.array([0.9, 0.8]), np.array([[0, 0, 55, 55]]), np.array([0]))
assert err["cls"] == 1 and err["tp"] == 1 and err["miss"] == 0, err
print("wrong-class detection explains but does not claim the GT:", err)

# a GT that only ever gets a wrong-class hit is explained, so not a miss
err = E.classify_errors(np.array([[0, 0, 50, 50]]), np.array([1]), np.array([0.9]),
                        np.array([[0, 0, 55, 55]]), np.array([0]))
assert err["cls"] == 1 and err["miss"] == 0, err

# an uncovered GT IS a miss, and a far-away detection is background
err = E.classify_errors(np.array([[500, 500, 550, 550]]), np.array([0]), np.array([0.9]),
                        np.array([[0, 0, 55, 55]]), np.array([0]))
assert err == {"tp": 0, "dupe": 0, "cls": 0, "loc": 0, "bkg": 1, "miss": 1}, err
print("uncovered GT counted as miss, far detection as bkg:", err)

lat = E.benchmark_latency(lambda s: model(pixel_values=s[0], pixel_mask=s[1]),
                          (pv[:1], pm[:1]), DEVICE, n=3, warmup=1)
print("latency:", {k: round(v, 2) for k, v in lat.items()})

# ==========================================================================
# The analysis layer: report / calibration / robustness / subsets.
# Everything below runs offline from the artifacts above -- no model, no GPU.
# ==========================================================================

import matplotlib.pyplot as plt

from cdlab import calibration as CAL, report as RP, robustness as RB, subsets as SS

TMP = Path(tempfile.mkdtemp())


def second_model_accumulator(jitter, seed):
    """A deliberately worse detector, so comparisons have something to compare."""
    a = E.DetectionAccumulator(maps.contiguous_to_cat)
    r = np.random.default_rng(seed)
    for iid in vc.image_ids:
        for ann in vc.anns_by_image[iid]:
            x, y, w, h = ann["bbox"]
            j = r.normal(0, jitter, 4)
            a.add(iid, [[x + j[0], y + j[1], x + w + j[2], y + h + j[3]]],
                  [float(r.uniform(0.05, 0.99))], [maps.cat_to_contiguous[ann["category_id"]]])
        a.add(iid, [[7.0, 7.0, 60.0, 60.0]], [float(r.uniform(0.01, 0.5))], [0])
    return a


acc2 = second_model_accumulator(jitter=12.0, seed=11)
res2 = E.evaluate("RF-DETR", acc2, splits["valid"]["annotations"], maps.names,
                  maps.contiguous_to_cat, verbose=False)
assert res2.metrics["AP50"] < res.metrics["AP50"], "the 'worse' model must actually be worse"

# --- 7. calibration --------------------------------------------------------
print("\n--- calibration ---")
# acc2 rather than acc: its scores are drawn from a continuum, so the sweep has
# a real grid to walk instead of the two distinct values acc happens to use.
matched = CAL.match_predictions(acc2, vc, maps, iou_thr=0.5, name="RF-DETR")
print(matched.summary())
assert matched.n_images == len(vc.image_ids)
assert sum(matched.n_gt_per_class.values()) == matched.n_gt, "per-class GT must sum to n_gt"
assert matched.is_tp.sum() > 0, "jittered GT should match most of the ground truth"
# scores must come back in descending order -- the cumulative sweep depends on it
assert np.all(np.diff(matched.scores) <= 0), "MatchedDetections.scores must be descending"

# the same thing, fed the three ways the docstring promises
_p = TMP / "preds_for_matching.json"
acc2.save(_p)
assert len(CAL.match_predictions(list(acc2.results), vc, maps)) == len(matched)
assert len(CAL.match_predictions(_p, vc, maps)) == len(matched), "path input broken"

sweep = CAL.threshold_sweep(matched, beta=2.0, min_precision=0.5, n_thresholds=60)
print(sweep.summary())
json.dumps(sweep.as_dict())                       # must stay JSON-safe
assert np.all(np.diff(sweep.recall) <= 1e-12), "recall must be non-increasing in tau"
assert np.all(np.diff(sweep.n_pred) <= 0), "kept-detection count must be non-increasing in tau"
# the sweep and the single-point evaluator must be the same function
for k, t in enumerate(sweep.thresholds):
    op = CAL.operating_point(matched, float(t), beta=2.0)
    assert abs(op["precision"] - sweep.precision[k]) < 1e-12, f"P disagrees at tau={t}"
    assert abs(op["recall"] - sweep.recall[k]) < 1e-12, f"R disagrees at tau={t}"
    assert op["tp"] == sweep.tp[k] and op["fp"] == sweep.fp[k], f"TP/FP disagree at tau={t}"
print(f"sweep agrees with operating_point at all {len(sweep.thresholds)} thresholds")

per_class = CAL.sweep_per_class(matched, min_support=1)
assert set(per_class) == set(maps.names)
assert all(v is None for v in CAL.sweep_per_class(matched, min_support=10**6).values()), \
    "min_support must suppress underpowered classes"

cal = CAL.reliability_diagram(matched, n_bins=5, min_bin_count=2)
print(cal.summary())
json.dumps(cal.as_dict())
assert cal.bin_count.sum() == cal.n, "binning lost detections"
# recompute ECE the slow, obvious way
_s, _y = matched.scores, matched.is_tp.astype(float)
_idx = np.clip(np.searchsorted(cal.bin_edges, _s, side="left") - 1, 0, len(cal.bin_edges) - 2)
_ece = sum(int((_idx == b).sum()) * abs(_y[_idx == b].mean() - _s[_idx == b].mean())
           for b in range(len(cal.bin_edges) - 1) if (_idx == b).any()) / len(_s)
assert abs(_ece - cal.ece) < 1e-12, f"ECE {cal.ece} != hand-computed {_ece}"
assert abs(cal.brier - float(np.mean((_s - _y) ** 2))) < 1e-12
assert abs(CAL.expected_calibration_error(matched, n_bins=5) - cal.ece) < 1e-12
CAL.reliability_diagram(matched, n_bins=5, strategy="uniform", min_bin_count=2)
print("ECE matches an independent recomputation")

# degenerate inputs that a real run produces and that used to raise
_const = E.DetectionAccumulator(maps.contiguous_to_cat)
for _iid in vc.image_ids:
    for _a in vc.anns_by_image[_iid]:
        _x, _y2, _w, _h = _a["bbox"]
        _const.add(_iid, [[_x, _y2, _x + _w, _y2 + _h]], [0.5],
                   [maps.cat_to_contiguous[_a["category_id"]]])
_cm = CAL.match_predictions(_const, vc, maps, name="constant-score")
_cc = CAL.reliability_diagram(_cm, n_bins=15)          # all quantiles collapse to one edge
assert _cc.bin_edges.size >= 2 and _cc.bin_count.sum() == _cc.n
CAL.plot_reliability_diagram(_cc)
_empty = CAL.match_predictions([], vc, maps, name="found-nothing")
assert len(_empty) == 0
_empty.summary()                                        # must not raise on an empty score array
matched.for_class(0).summary()
print("constant-score and empty-prediction paths ok")

matched2 = CAL.match_predictions(acc, vc, maps, name="jittered-GT")
sweep2 = CAL.threshold_sweep(matched2, n_thresholds=60)
CAL.plot_threshold_sweep(sweep)
CAL.plot_threshold_sweep_multi({"RF-DETR": sweep, "jittered-GT": sweep2}, min_precision=0.5)
CAL.plot_reliability_comparison({
    "RF-DETR": cal,
    "jittered-GT": CAL.reliability_diagram(matched2, n_bins=5, min_bin_count=2)})
plt.close("all")
print("calibration plots ok")

# --- 8. robustness ---------------------------------------------------------
print("\n--- robustness ---")
_by_size = {(vc.images[i]["width"], vc.images[i]["height"]): i for i in vc.image_ids}
assert len(_by_size) == len(vc.image_ids), "synthetic images must have unique sizes"
_gt_xyxy = {}
for _iid in vc.image_ids:
    _b = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
          for a in vc.anns_by_image[_iid]]
    _l = [maps.cat_to_contiguous[a["category_id"]] for a in vc.anns_by_image[_iid]]
    _gt_xyxy[_iid] = (np.asarray(_b, dtype=float).reshape(-1, 4), np.asarray(_l, dtype=int))


def oracle_predict(pil):
    """Perfect detector -- so any AP drop is the corruption, not the model."""
    b, l = _gt_xyxy[_by_size[pil.size]]
    return b, np.full(len(b), 0.9), l


_src = Image.open(splits["valid"]["images"] / vc.images[vc.image_ids[2]]["file_name"])
for cname in RB.CORRUPTIONS:
    for sev in (1, 5):
        out_a = RB.corrupt(_src, cname, sev, RB.corruption_rng(0, cname, sev, 2))
        out_b = RB.corrupt(_src, cname, sev, RB.corruption_rng(0, cname, sev, 2))
        assert out_a.size == _src.size, f"{cname} s{sev} changed the image size -> boxes invalid"
        assert np.array_equal(np.asarray(out_a), np.asarray(out_b)), \
            f"{cname} is not reproducible from corruption_rng -- models would see different pixels"
    assert RB.corrupt(_src, cname, 0).size == _src.size
print(f"all {len(RB.CORRUPTIONS)} corruptions size-preserving and byte-reproducible")

rob = RB.evaluate_under_corruption(
    oracle_predict, vc, splits["valid"]["images"], maps,
    corruptions=("jpeg_compression", "glare"), severities=(1, 5),
    model_name="oracle", n_images=4, seed=0,
    train_augmentations=["hflip"], cache_dir=TMP / "corrupt-cache", verbose=True)
print(rob.table())
assert len(rob.image_ids) == 4 and rob.image_ids == sorted(rob.image_ids)
# Not 1.0: the synthetic GT deliberately contains a zero-width box (guard 3),
# which nothing can ever match, so it is a permanent miss in the denominator.
assert rob.clean("AP50") > 0.7, f"oracle should be near-perfect on clean, got {rob.clean('AP50')}"
assert set(rob.corruptions) == {"jpeg_compression", "glare"}
assert np.isfinite(rob.mcr()) and np.isfinite(rob.mean_corrupted())
assert len(rob.rows()) == 4 and len(RB.comparison_rows({"oracle": rob})) == 1
_xs, _ys = rob.curve("glare", relative=True)
assert _xs.tolist() == [0, 1, 5] and _ys[0] == 1.0
assert list((TMP / "corrupt-cache").rglob("*.png")), "cache_dir wrote nothing"

_rp = rob.save(TMP / "robustness.json")
rob2 = RB.load_report(_rp)
assert rob2.model == rob.model and rob2.severities == rob.severities
assert rob2.metrics.keys() == rob.metrics.keys()
assert abs(rob2.mcr() - rob.mcr()) < 1e-12, "save/load round trip changed mCR"
print("robustness save/load round trip ok")

_b, _l = _gt_xyxy[vc.image_ids[2]]
RB.plot_corruption_grid(_src, severity=3, boxes=_b, labels=_l,
                        class_names=maps.names, image_id=vc.image_ids[2])
RB.plot_severity_sweep(_src, "glare", boxes=_b, labels=_l,
                       class_names=maps.names, image_id=vc.image_ids[2])
RB.plot_degradation_curves({"oracle": rob}, relative=True)
RB.plot_degradation_curves({"oracle": rob}, relative=False, by="model")
# a report with a clean baseline and no corruption rows must still plot
RB.plot_degradation_curves({"aborted": RB.RobustnessReport(
    model="aborted", clean_metrics={"AP50": 0.4}, metrics={}, image_ids=[0], severities=(1,))})
plt.close("all")
print("robustness plots ok")

# --- 9. subsets ------------------------------------------------------------
print("\n--- subsets ---")
sub_root, yolo_root = TMP / "subsets", TMP / "subsets-yolo"
sub_reports = SS.build_subsets(root, sub_root, fractions=[0.5, 1.0], seed=0,
                               yolo_root=yolo_root, verbose=True)
assert [r.fraction for r in sub_reports] == [0.5, 1.0]
for a_, b_ in zip(sub_reports, sub_reports[1:]):
    assert set(a_.image_ids) <= set(b_.image_ids), "subsets are not nested"
assert sub_reports[-1].n_images == len(tc.images), "the 100% subset must be the whole split"
for r_ in sub_reports:
    sub_coco = C.load_coco(sub_root / SS.frac_dir_name(r_.fraction) / "train" / "_annotations.coco.json")
    assert len(sub_coco.images) == r_.n_images
    # the guard that matters: a fraction must never shift the label space
    assert C.build_label_maps(sub_coco).names == maps.names, "label space drifted in a subset"
    # and valid must be byte-identical at every fraction
    v_ = sub_root / SS.frac_dir_name(r_.fraction) / "valid" / "_annotations.coco.json"
    assert v_.read_bytes() == splits["valid"]["annotations"].read_bytes(), "valid split was modified"
    assert (yolo_root / SS.frac_dir_name(r_.fraction) / "data.yaml").exists()
manifest = json.loads((sub_root / "subsets.json").read_text())
assert manifest["class_names"] == maps.names and manifest["fractions"] == [0.5, 1.0]
print("subsets nested, label space stable, valid split untouched")

# clustered sampling: near-duplicates must never straddle a boundary
_groups = {i: i // 3 for i in tc.image_ids}
_cl = SS.select_nested(tc, maps, fractions=[0.5, 1.0], seed=0, groups=_groups)
_sel = set(_cl[0].image_ids)
for _k in set(_groups.values()):
    _members = {i for i, g in _groups.items() if g == _k}
    assert _members <= _sel or not (_members & _sel), f"cluster {_k} was split across the boundary"
print(_cl[0].table())

fake_runs = TMP / "frac-runs"
for _m, _bump in (("detr", 0.0), ("yolo", 0.02)):
    for _f, _ap in ((50, 0.40), (100, 0.55)):
        _d = fake_runs / _m / f"frac{_f:03d}"
        _d.mkdir(parents=True)
        (_d / "metrics.json").write_text(json.dumps({"metrics": {"AP50": _ap + _bump}}))
    _d = fake_runs / _m / "frac100_seed1"
    _d.mkdir(parents=True)
    (_d / "metrics.json").write_text(json.dumps({"metrics": {"AP50": 0.57 + _bump}}))
curve = SS.collect_results(fake_runs)
assert set(curve) == {"detr", "yolo"} and set(curve["detr"]) == {0.5, 1.0}
assert len(curve["detr"][1.0]) == 2, "multiple seeds at one fraction must both be collected"
SS.plot_data_efficiency(curve, n_images={0.5: 6, 1.0: 12}, note="fixed epoch budget")
plt.close("all")
print("data-efficiency collection + plot ok")

# --- 10. report ------------------------------------------------------------
print("\n--- report ---")
runs_dir = TMP / "runs"
runs_dir.mkdir()
for slug, r_, a_, extra in (("detr", res, acc, {"short_side": 512}),
                            ("rfdetr", res2, acc2, {"resolution": 560})):
    d_ = runs_dir / slug
    d_.mkdir()
    E.save_result(r_, d_ / "metrics.json")
    a_.save(d_ / "predictions.json")
    # exactly the shape notebooks 02 / 03 write
    payload = {"name": r_.name, "latency": lat, "AP50": r_.metrics["AP50"],
               "AP": r_.metrics["AP"], "device": DEVICE.type, **extra}
    if slug == "detr":
        payload["params"] = E.count_params(model)     # nb03 never writes this
    (d_ / "bench.json").write_text(json.dumps(payload, indent=2))
# a half-finished run must be a footnote, not a crash and not a row of zeros
(runs_dir / "half").mkdir()
(runs_dir / "half" / "bench.json").write_text(json.dumps({"name": "Half", "latency": lat}))
stats_val = C.dataset_stats(vc, maps)
(runs_dir / "config.json").write_text(json.dumps({   # exactly nb01's shape
    "splits": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in splits.items()},
    "class_names": maps.names, "num_classes": maps.num_classes, "short_side": 512,
    "stats": {"train_per_class": stats["per_class"], "valid_per_class": stats_val["per_class"]}}))

SLUG_OF = {res.name: "detr", res2.name: "rfdetr"}
runs = RP.discover_runs(runs_dir)
assert [r.slug for r in runs] == ["detr", "half", "rfdetr"], [r.slug for r in runs]
assert [r.name for r in RP.reportable(runs)] == [res.name, res2.name]
assert RP.load_run(runs_dir / "detr").params_m == E.count_params(model)["total_m"]
assert RP.load_run(runs_dir / "rfdetr").params_m is None, "a missing params block must be None, not 20M"
assert any("no metrics.json" in n for n in RP.load_run(runs_dir / "half").notes)
assert RP.load_run(runs_dir / "detr").metric("AP50", "valid") == res.metrics["AP50"]
assert RP.load_run(runs_dir / "detr").latency_stage("forward")["median_ms"] == lat["median_ms"]
assert RP.load_run(runs_dir / "detr").latency_stage("e2e") is None
cfg = RP.load_config(runs_dir)
assert RP._support_counts(cfg, "valid") == stats_val["per_class"]
assert RP._gt_json_for(cfg, "valid") == splits["valid"]["annotations"]
problems = RP.check_consistency(runs, split="valid")
assert not problems, problems
print("run artifacts load and reconcile against metrics.json")

preds = {r.name: RP._load_predictions(r) for r in runs}
preds = {k: v for k, v in preds.items() if v}
assert set(preds) == set(SLUG_OF)
# verify_identity=True re-checks the private-COCOeval index arithmetic against
# stock COCOeval and raises if the resampling machinery is wrong
boot = RP.bootstrap_ap50(splits["valid"]["annotations"], preds, n_boot=25, seed=0,
                         split="valid", verify_identity=True)
for _name, _slug in SLUG_OF.items():
    _stored = RP.load_run(runs_dir / _slug).metric("AP50", "valid")
    assert abs(boot.point[_name] - _stored) < 1e-9, \
        f"{_name}: bootstrap point {boot.point[_name]} != metrics.json AP50 {_stored}"
iv_detr, iv_rf = boot.interval(res.name), boot.interval(res2.name)
assert iv_detr.lo <= iv_detr.point <= iv_detr.hi, iv_detr
print("bootstrap:", iv_detr.fmt(), "|", iv_rf.fmt(), "| delta",
      boot.delta_ci(res.name, res2.name).fmt())
json.dumps(boot.to_json())
assert RP.bootstrap_ap50(splits["valid"]["annotations"], {"x": []}, n_boot=2).samples == {}

(runs_dir / "uncertainty.json").write_text(json.dumps(boot.to_json(), indent=2))
loaded_iv = RP.load_uncertainty(runs_dir, split="valid")
assert set(loaded_iv) == set(SLUG_OF)
kept_iv, stale = RP.reconcile_intervals(runs, loaded_iv, "valid")
assert set(kept_iv) == set(loaded_iv) and not stale, stale
# a CI centred on a different number than metrics.json must be withheld, not printed
_bad = {res.name: RP.Interval(point=res.metrics["AP50"] - 0.2, lo=0.0, hi=1.0)}
_kept_bad, _stale_bad = RP.reconcile_intervals(runs, _bad, "valid")
assert _kept_bad == {} and _stale_bad, "an interval disagreeing with metrics.json must be withheld"
print("stale-interval guard:", _stale_bad[0][:90])

head = RP.headline_table(runs, intervals=kept_iv, split="valid", selection_split=None)
print(head)
assert head.count("\n") == 3, "one header, one separator, two model rows"
assert "Half" not in head, "a run with no metrics must not become a row of em dashes"
assert RP.DASH in RP.headline_table(runs, split="test"), "an unscored split must render as a dash"
pc = RP.per_class_table(runs, split="valid", support=RP._support_counts(cfg, "valid"))
print(pc)
for cls in maps.names:
    assert cls in pc
assert "underpowered" in pc, "the thin-class warning legend is the point of this table"
assert "⚠" in pc, "every class in a 6-image val split is underpowered and must be flagged"

figs = RP.make_figures(runs, TMP / "docs", split="valid")
assert len(figs) == 2 and all(f.exists() for f in figs), figs
assert [p.name for p in RP.make_figures(runs, TMP / "nope", split="valid", dry_run=True)] == \
    [p.name for p in figs] and not (TMP / "nope").exists(), "dry_run must not touch the disk"
plt.close("all")

block = RP.render_report(runs, device=DEVICE.type, torch_version=torch.__version__,
                         resolution="short side 512", generated_at="2026-01-01 00:00 UTC",
                         split="valid", selection_split=None, intervals=kept_iv,
                         support=RP._support_counts(cfg, "valid"),
                         figures=[f.name for f in figs], runs_dir="runs")
assert "MIN_SCORE=0.001" in block and "MAX_DETS=100" in block
assert "`half`: no metrics.json" in block, "an incomplete run must be footnoted"

readme = TMP / "README.md"
readme.write_text("# lab\n\nintro\n")
assert RP.inject_into_readme(readme, block) is True
assert RP.inject_into_readme(readme, block) is False, "second injection must be a no-op"
text = readme.read_text()
assert text.count("<!-- BENCH:START -->") == 1 and text.count("<!-- BENCH:END -->") == 1
assert text.startswith("# lab"), "injection clobbered the rest of the README"
# a block containing regex escapes must survive re.sub verbatim
RP.inject_into_readme(readme, r"| a \1 \g<0> $& |")
assert r"\g<0>" in readme.read_text()
RP.inject_into_readme(readme, block)

cli = ["--runs", str(runs_dir), "--readme", str(readme), "--figures", str(TMP / "docs2"),
       "--split", "test", "--n-boot", "10", "--seed", "0", "--date", "2026-01-01 00:00 UTC",
       "--device", DEVICE.type, "--torch-version", torch.__version__]
assert RP.main(cli) == 0
assert RP.main(cli + ["--check"]) == 0, "a freshly generated README must not read as stale"
RP.inject_into_readme(readme, "stale content")
assert RP.main(cli + ["--check"]) == 1, "--check must fail on a stale README"
plt.close("all")
print("report CLI round trip + --check staleness detection ok")

print("\nALL SMOKE TESTS PASSED")
