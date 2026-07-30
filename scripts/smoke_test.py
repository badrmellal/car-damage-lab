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

# --- 5b. notebook 02's introspection paths, which transformers keeps moving ---
# Two real breakages this guards against:
#   * SDPA attention (the default) fuses the softmax and returns an EMPTY
#     cross_attentions tuple, so notebook 02 sections 9-10 die on IndexError.
#   * transformers 5.x dropped the DetrConvModel wrapper, so
#     `backbone.conv_encoder` no longer exists.
eager = DetrForObjectDetection.from_pretrained(
    "facebook/detr-resnet-50", num_labels=maps.num_classes,
    ignore_mismatched_sizes=True, attn_implementation="eager").eval()
assert eager.config._attn_implementation == "eager"

grab = {}
conv_encoder = getattr(eager.model.backbone, "conv_encoder", eager.model.backbone)
hs = [eager.model.input_projection.register_forward_hook(
          lambda m, i, o: grab.update(hw=o.shape[-2:], proj=o.detach())),
      conv_encoder.register_forward_hook(lambda m, i, o: grab.update(bb=o))]
with torch.inference_mode():
    oa = eager(pixel_values=pv[:1], pixel_mask=pm[:1], output_attentions=True)
for h in hs:
    h.remove()

assert oa.cross_attentions, "eager attention returned no cross_attentions"
assert len(oa.cross_attentions) == eager.config.decoder_layers
fh, fw = int(grab["hw"][0]), int(grab["hw"][1])
assert fh * fw == oa.cross_attentions[-1].shape[-1], \
    f"feature grid {fh}x{fw} != attention width {oa.cross_attentions[-1].shape[-1]}"
assert grab["proj"].shape[1] == eager.config.d_model
print(f"attention introspection ok: {len(oa.cross_attentions)} decoder layers, "
      f"grid {fh}x{fw} matches attention width {fh*fw}")

# and the failure mode itself: default attention must NOT silently look fine
default = DetrForObjectDetection.from_pretrained(
    "facebook/detr-resnet-50", num_labels=maps.num_classes, ignore_mismatched_sizes=True).eval()
with torch.inference_mode():
    od = default(pixel_values=pv[:1], pixel_mask=pm[:1], output_attentions=True)
if default.config._attn_implementation != "eager":
    assert not od.cross_attentions, "expected the default impl to drop attentions"
    print(f"confirmed: default impl '{default.config._attn_implementation}' returns "
          "an empty cross_attentions tuple -- notebook 02 must load with eager")
del eager, default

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

# --- 11. smallclass --------------------------------------------------------
# The metric variants for a fine-grained taxonomy of small/thin objects. Every
# claim in cdlab/smallclass.py that can be checked without a real model is
# checked here: agreement with stock pycocotools where it promises agreement,
# an exact partition of the GT where it promises a partition, and shared
# bootstrap replicates where it promises replicates comparable to report.py's.
print("\n--- smallclass ---")
import warnings

from cdlab import smallclass as SC

GT_JSON = splits["valid"]["annotations"]
P_GOOD, P_BAD = preds[res.name], preds[res2.name]

# `load_gt` must pass an already-parsed COCO through, or a sweep reparses per call
_g = SC.load_gt(GT_JSON)
assert SC.load_gt(_g) is _g, "load_gt must not reparse an already-loaded COCO"

# the thresholded-predictions guard: acc's lowest score is 0.02, i.e. 20x MIN_SCORE
with warnings.catch_warnings(record=True) as _w:
    warnings.simplefilter("always")
    SC.build_eval(GT_JSON, P_GOOD)
assert any("look thresholded" in str(x.message) for x in _w), \
    "a prediction set missing its low-confidence tail must warn"
try:
    SC.build_eval(GT_JSON, [])
    raise AssertionError("empty predictions must raise NoDetections")
except E.NoDetections:
    pass
_rejected = False
try:
    SC.build_eval(GT_JSON, P_GOOD, surrogate="not-an-axis")
except ValueError:
    _rejected = True
assert _rejected, "an unknown surrogate axis must be rejected"
# the surrogate rewrite must land on a private copy: a notebook loads the GT once and reuses
# it, and a rewritten `area` silently moves boxes between COCO's own s/m/l buckets forever after
_areas_before = [a["area"] for a in sorted(_g.anns.values(), key=lambda x: x["id"])]
SC.build_eval(_g, P_GOOD, surrogate="log_aspect", area_rng=[[0.0, 1e9]], area_lbl=["all"])
assert [a["area"] for a in sorted(_g.anns.values(), key=lambda x: x["id"])] == _areas_before, \
    "build_eval left the caller's GT with rewritten areas"
print("build_eval guards ok (thresholded warning, NoDetections, bad axis, GT not mutated)")

warnings.simplefilter("ignore", UserWarning)   # the tail warning is now proven; stop repeating it

# --- the headline triad, and the claim that `macro` IS stock COCO mAP
hv = SC.headline_variants(GT_JSON, P_GOOD, maps.names)
assert list(hv) == ["class_agnostic", "pooled", "macro"], f"order is the argument: {list(hv)}"
assert all(isinstance(v, SC.VariantResult) for v in hv.values())
assert abs(hv["macro"].ap50 - res.metrics["AP50"]) < 1e-9, \
    f"macro variant must BE stock COCO mAP: {hv['macro'].ap50} != {res.metrics['AP50']}"
assert abs(hv["macro"].ap - res.metrics["AP"]) < 1e-9
for k, v in hv.items():
    assert v.ap_per_iou.shape == (10,), (k, v.ap_per_iou.shape)
    assert v.n_gt == vc.n_annotations, f"{k}: n_gt {v.n_gt} != {vc.n_annotations} GT boxes"
    assert v.n_dt_in_stratum == v.n_dt - v.n_dt_ignored
    assert v.underpowered is (v.n_gt < SC.UNDERPOWERED)
    print(f"  {k:<15} AP={v.ap:.4f} AP50={v.ap50:.4f} n_gt={v.n_gt} n_dt={v.n_dt} "
          f"n_dt_ignored={v.n_dt_ignored} n_dt_in_stratum={v.n_dt_in_stratum}")
print("headline triad ok; `macro` reproduces cdlab.evaluate to 1e-9")

# AP^Pool's stated invariant: on a single-class problem it must reproduce pycocotools
_g1 = json.loads(Path(GT_JSON).read_text())
_p1 = TMP / "gt_single_class.json"
_p1.write_text(json.dumps(dict(
    _g1, categories=[{"id": 1, "name": "damage"}],
    annotations=[dict(a, category_id=1) for a in _g1["annotations"]])))
_ev1 = SC.build_eval(_p1, [dict(p, category_id=1) for p in P_GOOD])
_pooled1 = SC.pooled_ap(_ev1)
_macro1 = np.array([SC._ap(_ev1.eval["precision"], i) for i in range(10)])
assert np.allclose(_pooled1, _macro1, atol=1e-9), (_pooled1, _macro1)
print("pooled_ap reproduces pycocotools exactly on a single-class problem")

# --- shared replicates: smallclass must land on report.py's exact resamples
_n_img = len(vc.image_ids)
orders = SC.shared_orders(_n_img, n_boot=25, seed=0)
assert orders.shape == (25, _n_img)
_ev_macro = SC.build_eval(GT_JSON, P_GOOD)
_before = np.array(_ev_macro.eval["precision"])
_reps = SC.bootstrap_variant(_ev_macro, orders)
assert np.allclose(_ev_macro.eval["precision"], _before), \
    "bootstrap_variant must restore the COCOeval it borrowed"
# `boot` above came from report.bootstrap_ap50(n_boot=25, seed=0) on these images.
# Identical numbers are the whole point: variants scored on different replicates
# are not comparable, and every sign-flip fraction computed from them is fiction.
assert np.allclose(_reps, boot.samples[res.name], atol=1e-12), \
    "smallclass replicates diverged from report.bootstrap_ap50's -- not comparable"
_ident = SC.bootstrap_variant(_ev_macro, np.arange(_n_img)[None, :])
assert abs(_ident[0] - hv["macro"].ap50) < 1e-9, "identity resample must reproduce the point estimate"
_pooled_reps = SC.bootstrap_variant(_ev_macro, np.arange(_n_img)[None, :], mode="pooled")
assert abs(_pooled_reps[0] - hv["pooled"].ap50) < 1e-9
print(f"bootstrap_variant matches report.bootstrap_ap50 on all 25 shared replicates "
      f"(AP50 {_reps.mean():.4f}+/-{_reps.std():.4f})")

hvb = SC.headline_variants(GT_JSON, P_GOOD, maps.names, boot_orders=orders)
assert all(v._replicates is not None and v._replicates.shape == (25,) for v in hvb.values())
print("headline_variants threads boot_orders into all three variants")

# --- percentile strata on a surrogate scalar
for ax in SC.AXES:
    _sv_c, _sv_p = SC.surrogate_values(vc, ax), SC.surrogate_values(GT_JSON, ax)
    assert np.allclose(np.sort(_sv_c), np.sort(_sv_p)), f"{ax}: CocoData and path disagree"
    _cuts, _pcts = SC.derive_cuts(_sv_c, (25, 50, 75))
    assert _cuts == sorted(_cuts) and _pcts == [25.0, 50.0, 75.0]
    print(f"  {ax:<14} n={len(_sv_c)} cuts={[round(c_, 4) for c_ in _cuts]}")
try:
    SC.surrogate_values(GT_JSON, "not-an-axis")
    raise AssertionError("an unknown surrogate axis must raise")
except ValueError:
    pass
# the cuts must be derived from the boxes COCOeval actually scores. The synthetic split has a
# w=0 box (guard 3), which `_surrogate`'s 1e-6 floor maps to |log2| ~ 25 and which would
# otherwise drag every percentile into the thinnest stratum -- the stratum the argument is about.
_all_sv, _cut_sv = SC.surrogate_values(vc, "log_aspect", scored_only=False), SC.surrogate_values(vc, "log_aspect")
assert len(_cut_sv) < len(_all_sv) and _all_sv.max() > 15.0 > _cut_sv.max(), \
    (len(_cut_sv), len(_all_sv), float(_all_sv.max()), float(_cut_sv.max()))
print(f"cut population excludes iscrowd/degenerate GT: {len(_cut_sv)}/{len(_all_sv)} boxes, "
      f"max |log2(w/h)| {_all_sv.max():.1f} -> {_cut_sv.max():.1f}")

# The real export is uniformly 640x640 (train 15166 / valid 773 / test 387), where min_side_rel
# is exactly min_side/640: identical strata, identical n_gt, identical AP, different labels. The
# axis stays because it is right on a variable-resolution export, but a silent no-op is worse
# than a warning -- so the warning is asserted here, on both paths that can reach it. The
# synthetic split above deliberately varies image size, which is why it is not degenerate there.
_uni = json.loads(Path(GT_JSON).read_text())
for _im in _uni["images"]:
    _im["width"], _im["height"] = 640, 640
_UNI_JSON = root / "uniform_640_gt.json"
_UNI_JSON.write_text(json.dumps(_uni))
_uni_coco = C.load_coco(_UNI_JSON)
with warnings.catch_warnings(record=True) as _w:
    warnings.simplefilter("always")
    _sv_rel, _sv_abs = SC.surrogate_values(_uni_coco, "min_side_rel"), SC.surrogate_values(_uni_coco, "min_side")
    _r_rel, _l_rel = SC._strata(_uni_coco, "min_side_rel")
    _r_abs, _l_abs = SC._strata(_uni_coco, "min_side")
    SC.build_eval(_UNI_JSON, P_GOOD, use_cats=False, surrogate="min_side_rel",
                  area_rng=_r_rel, area_lbl=_l_rel)
_degen = [x for x in _w if "CONSTANT at one image size" in str(x.message)]
assert len(_degen) >= 2, \
    f"a degenerate relative axis must warn on surrogate_values AND build_eval, got {len(_degen)}"
assert np.array_equal(_sv_rel, _sv_abs / 640.0), "min_side_rel is min_side/640 at one image size"
_assign = lambda rngs, vals: np.array([next(i for i, (lo, hi) in enumerate(rngs) if lo <= v <= hi)
                                       for v in vals])
assert np.array_equal(_assign(_r_rel, _sv_rel), _assign(_r_abs, _sv_abs)) and _l_rel != _l_abs, \
    "at one image size the relative axis must partition the GT exactly as min_side does"
print(f"uniform-640 GT: min_side_rel warns twice and reproduces min_side's strata box-for-box "
      f"({np.bincount(_assign(_r_abs, _sv_abs)).tolist()})")

st = SC.stratified_ap(GT_JSON, P_GOOD, axis="min_side_rel", boot_orders=orders[:5])
_pct = [k for k in st if not k.startswith("coco_")]
_coco = [k for k in st if k.startswith("coco_")]
assert _coco == ["coco_all", "coco_small", "coco_medium", "coco_large"], _coco
# the surrogate-area mechanism only means anything if the strata are a partition:
# every GT box in exactly one, none ignored on one side and counted on the other
assert sum(st[k].n_gt for k in _pct) == vc.n_annotations, \
    f"percentile strata are not a partition: {sum(st[k].n_gt for k in _pct)} != {vc.n_annotations}"
assert st["coco_all"].n_gt == vc.n_annotations
assert all(st[k]._replicates.shape == (5,) for k in _pct)
# BENCHMARK 3.3 guard 3: no stratum number without its CI -- including the comparison rows,
# which are exactly the ones the percentile-vs-absolute disagreement is measured against
assert all(st[k]._replicates.shape == (5,) for k in _coco), "the coco_* rows need a CI too"
# and they must be COCO: macro (useCats=1) on the GT's own `area`, not a class-agnostic number
# recomputed on the w*h areas the stratifier rewrote
for _k, _m in (("coco_all", "AP"), ("coco_small", "APs"), ("coco_medium", "APm"), ("coco_large", "APl")):
    _stock = res.metrics[_m]
    assert (abs(st[_k].ap - _stock) < 1e-9 if _stock > -1 else np.isnan(st[_k].ap)), \
        f"{_k}={st[_k].ap} is not COCO's {_m}={_stock}"
print("coco_* rows reproduce cdlab.evaluate's AP/APs/APm/APl exactly")
for k in _pct:
    print(f"  {k:<32} n_gt={st[k].n_gt:<4} AP50={st[k].ap50:.4f}")
assert sum(v.n_gt for k, v in SC.stratified_ap(
    GT_JSON, P_GOOD, axis="log_aspect", percentiles=(50,), use_cats=True).items()
    if not k.startswith("coco_")) == vc.n_annotations, "use_cats=True must still partition"
assert sum(v.n_gt for k, v in SC.stratified_ap(
    GT_JSON, P_GOOD, axis="min_side", cuts=[30.0, 60.0]).items()
    if not k.startswith("coco_")) == vc.n_annotations, "explicit cuts must still partition"
print("stratified_ap partitions the GT exactly on every axis")

# tied percentiles (a dataset of repeated box sizes) must not collapse two strata
# onto one dict key and silently drop a stratum's AP
for _c in ([0.05, 0.05, 0.05], [10.00001, 10.00002, 10.00003]):
    _r, _l = SC._strata(None, "min_side", cuts=_c)
    assert len(_l) == len(set(_l)) == len(_r), (_c, _l)
print("tied/near-tied percentile cuts keep one distinct key per stratum")

# --- IoU as a short-side test
assert np.allclose(SC.edge_tolerance_px([0.5, 0.75], 12.0), [4.0, 12.0 / 7]), "d = h(1-t)/(1+t)"
assert float(SC.edge_tolerance_px(1.0, 30.0)) == 0.0

sw = SC.iou_sweep(GT_JSON, P_GOOD, axis="log_aspect", percentiles=(50,))
_strata_keys = [k for k in sw if k.startswith("log_aspect")]
assert len(_strata_keys) == 2, _strata_keys
for s_ in _strata_keys:
    assert sw[s_].shape == sw["iou_thrs"].shape
    assert all(f"{_p}|{s_}" in sw for _p in ("n_gt", "n_dt_in", "short_side_px"))
    assert np.all(np.diff(sw[s_]) <= 1e-9), f"AP must be non-increasing in the IoU threshold ({s_})"
    print(f"  {s_:<28} n_gt={int(sw['n_gt|' + s_][0]):<4} "
          f"median short side={float(sw['short_side_px|' + s_][0]):.1f}px")
# axis=None makes the sweep and the stock eval the same population, which is the
# only case where the curve is required to land on COCO's own AP50/AP75
sw0 = SC.iou_sweep(GT_JSON, P_GOOD, axis=None)
_j = int(np.argmin(np.abs(sw0["iou_thrs"] - 0.5)))
# TWO anchors, because they are two different numbers and one used to ship under the other's
# name: "coco_*" is macro COCO at EVERY use_cats (what a reader will quote), "class_agnostic_*"
# is the class-blind pair, and the curve -- drawn at `use_cats` -- lands on the MATCHING one.
assert abs(float(sw0["coco_ap50"][0]) - res.metrics["AP50"]) < 1e-9, \
    "coco_ap50 must be COCO's macro AP50 even at use_cats=False"
assert abs(float(sw0["coco_ap75"][0]) - res.metrics["AP75"]) < 1e-9
assert abs(float(sw0["class_agnostic_ap50"][0]) - hv["class_agnostic"].ap50) < 1e-9
assert abs(sw0["all"][_j] - float(sw0["class_agnostic_ap50"][0])) < 1e-9, \
    "at use_cats=False the curve is anchored on the class-agnostic AP50"
sw0c = SC.iou_sweep(GT_JSON, P_GOOD, axis=None, use_cats=True)
assert abs(sw0c["all"][_j] - float(sw0c["coco_ap50"][0])) < 1e-9, \
    "at use_cats=True the curve must land on COCO's own AP50"
assert np.allclose(SC.iou_sweep(GT_JSON, P_GOOD, iou_thrs=[0.25, 0.5, 0.75],
                                axis="log_aspect", percentiles=(50,))["iou_thrs"],
                   [0.25, 0.5, 0.75])
print("iou_sweep monotone in tau and anchored on stock COCO AP50")

# --- the private-API surgery must guard ITSELF on the strides report.py never exercises:
# A>1 (stratified areaRng), area_idx != 0, useCats=0 (K collapses to 1), and the pooled
# reduction, which bypasses accumulate() entirely
_rngs, _lbls = SC._strata(vc, "min_side_rel")
_ev_str = SC.build_eval(GT_JSON, P_GOOD, use_cats=False, surrogate="min_side_rel",
                        area_rng=_rngs, area_lbl=_lbls)
_reps2, _k2 = SC.bootstrap_variant(_ev_str, orders[:5], area_idx=2, return_classes=True)
assert _reps2.shape == _k2.shape == (5,) and (_k2 == 1).all(), "useCats=0 collapses K to 1"
_shape_rejected = False
try:
    SC.bootstrap_variant(_ev_macro, orders[:, :-1])
except ValueError:
    _shape_rejected = True
assert _shape_rejected, "an order built for a different image set must be rejected, not scored"
# and the guard has to actually fire. Perturb the point estimate the surgery is checked
# against: identity resampling must then disagree with it and raise.
_ev_lie = SC.build_eval(GT_JSON, P_GOOD)
_ev_lie.eval["precision"] = _ev_lie.eval["precision"] * 0.5
_guard_fired = False
try:
    SC.bootstrap_variant(_ev_lie, np.arange(_n_img)[None, :])
except AssertionError:
    _guard_fired = True
assert _guard_fired, "the identity guard must fire when the surgery and the point estimate disagree"
print("bootstrap_variant guards its own strides (A>1, area_idx=2, useCats=0, pooled) and "
      "rejects unpaired orders")

# --- rankings: the table that decides whether any of this earns publication
variant_scores, replicates = {}, {}
for _sys, _P in (("jittered-GT", P_GOOD), ("RF-DETR", P_BAD)):
    for _vk, _v in SC.headline_variants(GT_JSON, _P, maps.names, boot_orders=orders).items():
        variant_scores.setdefault(f"{_vk}_ap50", {})[_sys] = _v.ap50
        replicates.setdefault(f"{_vk}_ap50", {})[_sys] = _v._replicates
rk = SC.collect_rankings(variant_scores)
for _v, _r in rk.items():
    assert _r["order"][0] == "jittered-GT", f"{_v}: the better model must rank first ({_r['order']})"
    assert _r["rank"] == {"jittered-GT": 1, "RF-DETR": 2}, (_v, _r["rank"])
_nan_rk = SC.collect_rankings({"x": {"a": float("nan"), "b": 0.1}})["x"]
assert _nan_rk["order"] == ["b"] and _nan_rk["unscorable"] == ["a"], \
    f"a nan score is unscorable, not worst-ranked: {_nan_rk}"

tau = SC.kendall_tau_vs_reference(variant_scores, "macro_ap50")
assert set(tau) == set(variant_scores)
assert all(np.isnan(t) for t in tau.values()), \
    "2 systems is below the >=3 gate -- tau must be nan, not a fabricated 1.0"
_many = {v: {f"s{i}": x for i, x in enumerate((0.5, 0.4, 0.3, 0.2))}
         for v in ("macro_ap50", "pooled_ap50")}
_many["pooled_ap50"]["s1"] = 0.9                      # a genuine re-ranking
_tm = SC.kendall_tau_vs_reference(_many, "macro_ap50")
assert abs(_tm["macro_ap50"] - 1.0) < 1e-12, "a variant against itself is tau=1"
assert _tm["pooled_ap50"] < 1.0, _tm
print(f"kendall tau: self=1.0, detects a re-ranking at tau={_tm['pooled_ap50']:.3f}, "
      "nan below 3 systems")

flip = SC.sign_flip_fraction(replicates, "jittered-GT", "RF-DETR")
assert set(flip) == set(replicates) and all(0.0 <= f <= 1.0 for f in flip.values()), flip
assert SC.sign_flip_fraction(replicates, "jittered-GT", "absent") == {}, \
    "a system missing from the replicates must be skipped, not compared against None"
print("sign_flip_fraction:", {k: round(v, 3) for k, v in flip.items()})

rank_path = SC.write_rankings(runs_dir, variant_scores, replicates, boot_orders=orders, seed=0)
assert rank_path.name == "rankings.json" and rank_path.exists()
rank_payload = json.loads(rank_path.read_text())
assert set(rank_payload) >= {"reference", "systems", "n_systems", "pairs", "point_scores",
                             "rankings", "kendall_tau_vs_reference", "decision_rule",
                             "decision_rule_applicable", "decision_rule_status", "bootstrap"}
assert rank_payload["systems"] == ["RF-DETR", "jittered-GT"]
assert "RF-DETR|jittered-GT" in rank_payload["pairs"]
assert set(rank_payload["pairs"]["RF-DETR|jittered-GT"]) == {"flip", "unresolved", "not_computed"}
# the rule needs >= 12 systems. With 2, tau_b is a coin flip, and printing it next to the rule
# without saying so reads as though the pre-registered test had been run and passed or failed.
assert rank_payload["decision_rule_applicable"] is False
assert rank_payload["decision_rule_status"].startswith("NOT EVALUATED"), rank_payload["decision_rule_status"]
assert str(SC.MIN_SYSTEMS_FOR_RULE) in rank_payload["decision_rule_status"]
# and the replicates carry the evidence that they were PAIRED, not merely equinumerous
_bp = rank_payload["bootstrap"]
assert _bp["seed"] == 0 and _bp["n_boot"] == 25 and _bp["n_images"] == _n_img
assert _bp["orders_sha1"] == SC.orders_provenance(orders, seed=0)["orders_sha1"]
assert rank_payload["unresolved_band"] == list(SC.UNRESOLVED_BAND)
# the pre-registered rule has to travel with the numbers it judges, or it is not
# pre-registered -- it is a sentence somebody can quietly drop later
assert "0.9" in rank_payload["decision_rule"] and "BENCHMARK.md" in rank_payload["decision_rule"]
json.dumps(rank_payload)                              # must stay JSON-safe
_no_reps = json.loads(SC.write_rankings(runs_dir, variant_scores).read_text())["pairs"]["RF-DETR|jittered-GT"]
assert _no_reps["flip"] == {}, "with no replicates the flip fractions must be empty, not invented"
assert _no_reps["not_computed"] == sorted(variant_scores), \
    "an empty flip dict must be labelled 'never computed', not read as 'resolved everywhere'"
print("write_rankings ->", rank_path.name, "| carries the pre-registered decision rule")
assert SC.UNDERPOWERED == 25, "the underpowered gate must stay aligned with cdlab.report"
# the three IoU tolerance geometries, pinned. BENCHMARK.md quotes all three and an
# earlier revision conflated shrink with grow; these asserts stop that recurring.
import numpy as _np
_s = 324.0
_translate = SC.edge_tolerance_px(_np.array([0.75, 0.5]), _s)
_shrink = _s * (1 - _np.sqrt([0.75, 0.5])) / 2
_grow = _s * (1 / _np.sqrt([0.75, 0.5]) - 1) / 2
assert _np.allclose(_translate, [46.29, 108.0], atol=0.5), _translate
assert _np.allclose(_shrink, [21.7, 47.4], atol=0.5), _shrink
assert _np.allclose(_grow, [25.1, 67.1], atol=0.5), _grow
assert _shrink[0] < _grow[0] < _translate[0], "tolerance ordering broke"
print(f"IoU tolerance on a {_s:.0f}px box @0.75: translate {_translate[0]:.0f} / "
      f"shrink {_shrink[0]:.0f} / grow {_grow[0]:.0f} px -- all three distinct, as documented")

print("smallclass ok")

print("\nALL SMOKE TESTS PASSED")
