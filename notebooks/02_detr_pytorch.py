# %% [markdown]
# # 02 - DETR, opened up
#
# We fine-tune `facebook/detr-resnet-50` with a **hand-written PyTorch training
# loop**, and along the way rebuild the two pieces that make DETR different from
# every detector before it:
#
# 1. the **Hungarian matcher** - detection as bipartite set matching, so there
#    are no anchors and no NMS;
# 2. the **set-prediction loss** - classification + L1 + GIoU on matched pairs
#    only, everything else pushed to "no object".
#
# We write both ourselves and then check them numerically against HuggingFace's
# internal implementation. If your version agrees to 1e-5, you understand DETR.
#
# Then we look inside: cross-attention per object query, query specialisation,
# backbone feature maps, and a TIDE-style breakdown of *which kind* of wrong the
# model is.

# %%
import sys, json, math, time
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from cdlab import coco as C, dataset as D, viz as V, evaluate as E
from cdlab.device import check_env, seed_everything, sync

seed_everything(0)
env = check_env()
print(env)
DEVICE = env.device

cfg = json.loads((ROOT / "runs" / "config.json").read_text())
CLASS_NAMES = cfg["class_names"]
NUM_CLASSES = cfg["num_classes"]
SHORT_SIDE, MAX_SIZE = cfg["short_side"], cfg["max_size"]
print(f"{NUM_CLASSES} classes: {CLASS_NAMES}")

# %%
maps = C.LabelMaps(
    names=CLASS_NAMES,
    cat_to_contiguous={int(k): v for k, v in cfg["cat_to_contiguous"].items()},
    contiguous_to_cat={int(k): v for k, v in cfg["contiguous_to_cat"].items()},
    dropped=[],
)

train_ds = D.CocoDetection(
    cfg["splits"]["train"]["images"], cfg["splits"]["train"]["annotations"], maps,
    transforms=D.train_transforms(SHORT_SIDE, MAX_SIZE),
)
val_ds = D.CocoDetection(
    cfg["splits"]["valid"]["images"], cfg["splits"]["valid"]["annotations"], maps,
    transforms=D.eval_transforms(SHORT_SIDE, MAX_SIZE),
)

NUM_WORKERS = 0 if DEVICE.type == "mps" else 4
BATCH = cfg["batch_size"]
train_loader = DataLoader(train_ds, BATCH, shuffle=True, collate_fn=D.collate_padded,
                          num_workers=NUM_WORKERS, drop_last=True)
val_loader = DataLoader(val_ds, BATCH, shuffle=False, collate_fn=D.collate_padded,
                        num_workers=NUM_WORKERS)
print(len(train_ds), "train /", len(val_ds), "val")

# %% [markdown]
# ## 1. Load DETR and read its shape
#
# `ignore_mismatched_sizes=True` is what lets us swap the 91-class COCO head for
# our own. Everything else - backbone, encoder, decoder, the 100 learned object
# query embeddings - is kept.
#
# If `from_pretrained` complains about `timm`, either `pip install timm` or pass
# `revision="no_timm"` to use HuggingFace's own ResNet implementation.

# %%
from transformers import DetrForObjectDetection, DetrConfig

# attn_implementation="eager" is REQUIRED here, and it is not optional cosmetics.
# transformers defaults to SDPA (torch scaled_dot_product_attention), which is
# faster but fuses the softmax and never materialises the attention matrix. With
# SDPA, `output_attentions=True` prints a warning and then returns an EMPTY
# tuple -- so `out.cross_attentions[-1]` raises `IndexError: tuple index out of
# range`, several cells later, far from the cause. Sections 9 and 10 of this
# notebook are entirely about those attention maps.
#
# Set ATTN to None to get the faster default once you no longer need the maps
# (training is ~10-20% quicker); every attention cell will then be skipped
# loudly rather than crashing.
ATTN = "eager"

model = DetrForObjectDetection.from_pretrained(
    "facebook/detr-resnet-50",
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True,
    **({"attn_implementation": ATTN} if ATTN else {}),
).to(DEVICE)

HAS_ATTN = model.config._attn_implementation == "eager"
print(f"attention implementation: {model.config._attn_implementation} "
      f"-> attention maps {'available' if HAS_ATTN else 'NOT available'}")

conf: DetrConfig = model.config
print(f"d_model={conf.d_model}  queries={conf.num_queries}  "
      f"enc={conf.encoder_layers}  dec={conf.decoder_layers}  heads={conf.encoder_attention_heads}")
print("loss coefficients:", dict(bbox=conf.bbox_loss_coefficient, giou=conf.giou_loss_coefficient,
                                 eos=conf.eos_coefficient))
print("matcher costs:", dict(cls=conf.class_cost, bbox=conf.bbox_cost, giou=conf.giou_cost))
print("params:", E.count_params(model))

# %% [markdown]
# ### Where do the parameters live?
#
# ~60% is the frozen-BN ResNet-50 backbone. This is why the backbone gets a
# 10x smaller learning rate: it already knows what an edge and a car panel look
# like, and blowing it up on 15,166 images (22,006 boxes, 4,025 of them one
# class) is the fastest way to overfit.

# %%
groups = {}
for n, p in model.named_parameters():
    key = ("backbone" if "backbone" in n else
           "encoder" if ".encoder." in n else
           "decoder" if ".decoder." in n else
           "query_embed" if "query_position" in n or "query_embed" in n else
           "heads")
    groups[key] = groups.get(key, 0) + p.numel()

fig, ax = plt.subplots(figsize=(6.5, 3))
k = list(groups); v = [groups[i] / 1e6 for i in k]
bars = ax.barh(k, v, color=[V.class_color(i) for i in range(len(k))])
ax.bar_label(bars, fmt="%.1fM", fontsize=8); ax.set_xlabel("params (M)")
ax.set_title("where DETR's weight is"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. One forward pass, dissected
#
# DETR outputs a **fixed set of 100 predictions, always**. No proposals, no
# anchors, no confidence-ordered list. Class index `NUM_CLASSES` is the special
# "no object" (`Ø`) slot, and on a normal image ~95 of the 100 queries land
# there.

# %%
pixel_values, pixel_mask, targets = next(iter(val_loader))
pixel_values, pixel_mask = pixel_values.to(DEVICE), pixel_mask.to(DEVICE)

model.eval()
with torch.inference_mode():
    out = model(pixel_values=pixel_values, pixel_mask=pixel_mask,
                output_attentions=HAS_ATTN, output_hidden_states=True)

print("logits    ", tuple(out.logits.shape), " <- [B, queries, NUM_CLASSES+1], last index = no-object")
print("pred_boxes", tuple(out.pred_boxes.shape), " <- cxcywh, normalised to [0,1]")
if out.cross_attentions:
    print("cross_attentions:", len(out.cross_attentions), "decoder layers, each",
          tuple(out.cross_attentions[-1].shape), " <- [B, heads, queries, H*W]")
else:
    print("cross_attentions: EMPTY -- SDPA fuses the softmax and never builds the "
          "attention matrix. Reload with attn_implementation='eager' (see the cell above).")

probs = out.logits.softmax(-1)[0]
no_obj = probs.argmax(-1).eq(NUM_CLASSES).sum().item()
print(f"\nqueries predicting no-object on image 0: {no_obj}/{conf.num_queries}")

# %% [markdown]
# ### How confident is each query, and about what?

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.4))
im = axes[0].imshow(probs.T.cpu().numpy(), aspect="auto", cmap="viridis")
axes[0].set_yticks(range(NUM_CLASSES + 1))
axes[0].set_yticklabels(CLASS_NAMES + ["Ø no-object"], fontsize=7)
axes[0].set_xlabel("query slot"); axes[0].set_title("softmax per query")
plt.colorbar(im, ax=axes[0], shrink=0.8)

fg = 1 - probs[:, -1]
axes[1].bar(range(len(fg)), fg.cpu().numpy(), color="#4C72B0")
axes[1].axhline(0.5, color="#C44E52", ls="--", lw=1)
axes[1].set_xlabel("query slot"); axes[1].set_ylabel("P(object)")
axes[1].set_title("1 - P(no-object). untrained head -> flat.")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Decode by hand
#
# DETR's post-processing is three lines. Writing it yourself (rather than
# calling `processor.post_process_object_detection`) is worth it, because
# **this is where model-to-model comparisons go wrong** - RF-DETR and YOLO use
# different decode rules and you need to know exactly what each one does.

# %%
def detr_decode(logits, pred_boxes, target_sizes, topk: int | None = None):
    """logits [B,Q,C+1], pred_boxes [B,Q,4] cxcywh-normalised.

    topk=None -> DETR's rule: one class per query (argmax over real classes).
    topk=k    -> Deformable-DETR's rule: flatten (query x class) and take the
                 k best pairs, so one query may emit two overlapping objects.
    """
    prob = logits.softmax(-1)[..., :-1]          # drop the no-object logit
    results = []
    for b in range(logits.shape[0]):
        h, w = target_sizes[b]
        if topk is None:
            scores, labels = prob[b].max(-1)
            boxes = D.cxcywh_to_xyxy(pred_boxes[b])
        else:
            flat = prob[b].flatten()
            scores, idx = flat.topk(min(topk, flat.numel()))
            labels = idx % prob.shape[-1]
            boxes = D.cxcywh_to_xyxy(pred_boxes[b][idx // prob.shape[-1]])
        scale = torch.tensor([w, h, w, h], device=boxes.device, dtype=boxes.dtype)
        results.append({"boxes": boxes * scale, "scores": scores, "labels": labels})
    return results

sizes = [t["orig_size"].tolist() for t in targets]
dec = detr_decode(out.logits, out.pred_boxes, sizes)
print("image 0, top 5 by score:")
order = dec[0]["scores"].argsort(descending=True)[:5]
for i in order:
    print(f"  {CLASS_NAMES[dec[0]['labels'][i]]:<20} {dec[0]['scores'][i]:.3f}  "
          f"{dec[0]['boxes'][i].tolist()}")

# %% [markdown]
# ## 3. Build the Hungarian matcher yourself
#
# This is the heart of DETR. For every image: build a `[100 queries x N targets]`
# cost matrix, then solve the assignment problem exactly with
# `scipy.optimize.linear_sum_assignment`. Each ground-truth box is claimed by
# exactly one query. Every unclaimed query is trained to say "no object".
#
# That is *why* DETR needs no NMS: duplicates are penalised at the loss, not
# removed at inference.
#
# The classification term uses `-p(class)` rather than a log-likelihood. The
# DETR paper says this deliberately: it keeps the classification cost on the
# same numeric scale as the L1 and GIoU terms so the three costs stay
# commensurable.

# %%
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou

@torch.no_grad()
def hungarian_match(logits, pred_boxes, targets_norm,
                    cost_class=1.0, cost_bbox=5.0, cost_giou=2.0, return_cost=False):
    """targets_norm: list of dicts with 'labels' [N] and 'boxes' [N,4] cxcywh-normalised."""
    B, Q = logits.shape[:2]
    out_prob = logits.flatten(0, 1).softmax(-1)     # [B*Q, C+1]
    out_bbox = pred_boxes.flatten(0, 1)             # [B*Q, 4]

    tgt_ids = torch.cat([t["labels"] for t in targets_norm])
    tgt_bbox = torch.cat([t["boxes"] for t in targets_norm])
    if tgt_ids.numel() == 0:
        empty = [(torch.as_tensor([], dtype=torch.int64),) * 2] * B
        return (empty, None) if return_cost else empty

    c_class = -out_prob[:, tgt_ids]                                   # [B*Q, sum_N]
    c_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)                     # L1 in cxcywh
    c_giou = -generalized_box_iou(D.cxcywh_to_xyxy(out_bbox), D.cxcywh_to_xyxy(tgt_bbox))

    Cm = (cost_class * c_class + cost_bbox * c_bbox + cost_giou * c_giou).view(B, Q, -1).cpu()
    sizes = [len(t["boxes"]) for t in targets_norm]
    # split along the target axis, then keep each image's own [Q, n_i] slice
    per_image = [c[i] for i, c in enumerate(Cm.split(sizes, -1))]
    indices = [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
               for i, j in (linear_sum_assignment(c) for c in per_image)]
    return (indices, per_image) if return_cost else indices


def to_detr_targets(targets, device):
    """Our dataset target -> DETR's expected form: cxcywh normalised by the
    image's own (pre-padding) size."""
    out = []
    for t in targets:
        h, w = t["size"].tolist()
        out.append({
            "labels": t["labels"].to(device),
            "boxes": D.boxes_to_cxcywh_normalized(t["boxes"].to(device), h, w),
            "class_labels": t["labels"].to(device),   # HF's key name
        })
    return out

tn = to_detr_targets(targets, DEVICE)
indices, costs = hungarian_match(out.logits, out.pred_boxes, tn, return_cost=True)
for b, (qi, ti) in enumerate(indices):
    print(f"image {b}: {len(ti)} targets -> query slots {qi.tolist()}")

# %% [markdown]
# ### Look at the assignment
#
# Left: the cost matrix. Red squares are what the solver picked - one per
# column, exactly one query per ground-truth box, chosen jointly rather than
# greedily. Right: which box each matched query is currently predicting.

# %%
b = int(np.argmax([len(t["labels"]) for t in tn]))   # busiest image in the batch
qi, ti = indices[b]

# 100 rows is unreadable -- show the matched queries plus a random sample of the rest
others = torch.randperm(costs[b].shape[0])[:24]
rows = torch.cat([qi, others[~torch.isin(others, qi)]])
V.plot_cost_matrix(costs[b][rows], (np.arange(len(qi)), ti.numpy()),
                   query_ids=[f"q{int(q)}" for q in rows],
                   title=f"image {b}: {len(qi)} matched rows on top, unmatched below")
plt.show()

# Overlay in the NETWORK frame (t['size']), which is what pixel_values holds.
h, w = targets[b]["size"].tolist()
matched = D.cxcywh_to_xyxy(out.pred_boxes[b][qi.to(DEVICE)]) * torch.tensor(
    [w, h, w, h], device=DEVICE, dtype=torch.float32)
mprob = out.logits[b][qi.to(DEVICE)].softmax(-1)[:, :-1]
V.compare_gt_pred(
    D.denormalize(pixel_values[b].cpu()), targets[b]["boxes"], targets[b]["labels"],
    matched.cpu(), mprob.argmax(-1).cpu(), mprob.max(-1).values.cpu(),
    class_names=CLASS_NAMES, title="what the matched queries predict, before fine-tuning")
plt.show()

# %% [markdown]
# ## 4. Build the loss yourself, then check it against HuggingFace
#
# Three terms:
#
# * `loss_ce`   - cross-entropy over all 100 queries. Unmatched queries get the
#   `Ø` label, weighted by `eos_coefficient=0.1` so the 95 background slots
#   don't drown the 5 real ones.
# * `loss_bbox` - L1 on matched pairs, in normalised cxcywh, divided by the
#   number of ground-truth boxes in the batch.
# * `loss_giou` - `1 - GIoU`. L1 alone is scale-dependent: the same 10px error
#   costs far more IoU on a small box than on a large one. That is the general
#   argument, and it is *weaker than usual on this dataset*, where ~97% of boxes
#   are COCO-large and the scale spread is narrow. What still earns GIoU its
#   place here is the second property: it keeps giving gradient when the boxes do
#   not overlap at all, which is exactly the regime of an untrained query.

# %%
def detr_loss(logits, pred_boxes, targets_norm, indices, num_classes,
              eos_coef=0.1, w_ce=1.0, w_bbox=5.0, w_giou=2.0):
    B, Q = logits.shape[:2]
    device = logits.device

    # --- classification over every query
    idx_b = torch.cat([torch.full_like(qi, b) for b, (qi, _) in enumerate(indices)]).to(device)
    idx_q = torch.cat([qi for qi, _ in indices]).to(device)
    tgt_cls_matched = torch.cat([t["labels"][ti] for t, (_, ti) in zip(targets_norm, indices)])

    target_classes = torch.full((B, Q), num_classes, dtype=torch.int64, device=device)
    target_classes[idx_b, idx_q] = tgt_cls_matched.to(device)

    empty_weight = torch.ones(num_classes + 1, device=device)
    empty_weight[-1] = eos_coef
    loss_ce = F.cross_entropy(logits.transpose(1, 2), target_classes, empty_weight)

    # --- boxes, on matched pairs only
    num_boxes = max(sum(len(t["labels"]) for t in targets_norm), 1)
    if idx_q.numel() == 0:
        z = logits.sum() * 0
        return {"loss_ce": loss_ce, "loss_bbox": z, "loss_giou": z}, w_ce * loss_ce

    src_boxes = pred_boxes[idx_b, idx_q]
    tgt_boxes = torch.cat([t["boxes"][ti] for t, (_, ti) in zip(targets_norm, indices)]).to(device)

    loss_bbox = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / num_boxes
    giou = torch.diag(generalized_box_iou(D.cxcywh_to_xyxy(src_boxes), D.cxcywh_to_xyxy(tgt_boxes)))
    loss_giou = (1 - giou).sum() / num_boxes

    parts = {"loss_ce": loss_ce, "loss_bbox": loss_bbox, "loss_giou": loss_giou}
    total = w_ce * loss_ce + w_bbox * loss_bbox + w_giou * loss_giou
    return parts, total

mine, mine_total = detr_loss(out.logits, out.pred_boxes, tn, indices, NUM_CLASSES,
                             eos_coef=conf.eos_coefficient,
                             w_bbox=conf.bbox_loss_coefficient, w_giou=conf.giou_loss_coefficient)

with torch.inference_mode():
    hf = model(pixel_values=pixel_values, pixel_mask=pixel_mask,
               labels=[{"class_labels": t["class_labels"], "boxes": t["boxes"]} for t in tn])

print(f"{'term':<12}{'ours':>12}{'huggingface':>14}{'delta':>12}")
for k in ("loss_ce", "loss_bbox", "loss_giou"):
    a, b_ = float(mine[k]), float(hf.loss_dict[k])
    print(f"{k:<12}{a:>12.6f}{b_:>14.6f}{abs(a-b_):>12.2e}")
print(f"{'total':<12}{float(mine_total):>12.6f}{float(hf.loss):>14.6f}{abs(float(mine_total)-float(hf.loss)):>12.2e}")
print("\nIf these agree to ~1e-5, your matcher and loss are DETR's.")

# %% [markdown]
# ### Experiment: what does each loss term actually buy you?
#
# Take a matched prediction, sweep its box away from the target, and plot each
# loss term. You can see directly why GIoU is in there: past zero overlap, IoU
# loss is flat (no gradient) while GIoU keeps sloping.

# %%
from torchvision.ops import box_iou

tgt = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
shifts = np.linspace(0, 0.6, 60)
l1s, gious, ious = [], [], []
for s in shifts:
    pred = torch.tensor([[0.5 + s, 0.5, 0.2, 0.2]])
    l1s.append(F.l1_loss(pred, tgt, reduction="sum").item())
    gious.append(1 - generalized_box_iou(D.cxcywh_to_xyxy(pred), D.cxcywh_to_xyxy(tgt))[0, 0].item())
    ious.append(1 - box_iou(D.cxcywh_to_xyxy(pred), D.cxcywh_to_xyxy(tgt))[0, 0].item())

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(shifts, l1s, label="L1", color=V.class_color(0))
ax.plot(shifts, gious, label="1 - GIoU", color=V.class_color(2))
ax.plot(shifts, ious, label="1 - IoU (flat = no gradient)", color=V.class_color(3), ls="--")
ax.axvline(0.2, color="k", lw=0.8); ax.text(0.205, 0.1, "boxes stop overlapping", fontsize=7)
ax.set_xlabel("centre shift (normalised)"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
ax.set_title("why DETR uses L1 + GIoU and not IoU")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Optimiser, param groups, schedule
#
# DETR's recipe, and the parts that matter at this batch size and dataset size
# (15,166 train images -- moderate, not small):
#
# * backbone at `1e-5`, everything else at `1e-4`. Not optional - a single LR
#   wrecks the pretrained ResNet.
# * `AdamW`, weight decay `1e-4`.
# * **gradient clipping at 0.1**. DETR is unusually sensitive; without this the
#   first hundred steps can blow the transformer up.
# * step LR drop at ~2/3 of training.
#
# Dry-run the schedule before spending the compute on it.

# %%
# DETR's published recipe is lr=1e-4 (backbone 1e-5) at an EFFECTIVE BATCH OF 16
# -- 2 images per GPU across 8 GPUs. Learning rate scales linearly with batch
# size, so at batch 4 the reference LR is 4x too hot.
#
# What too-hot looks like, so you recognise it in the live plot: `loss_ce` keeps
# falling (classification is easy and robust) while `loss_bbox` and `loss_giou`
# bottom out and then climb back to their INITIAL values, and `grad_norm`
# re-explodes. The box head has diverged and the classification curve hides it.
# It shows up as the LR ramp approaches its peak.
REFERENCE_BATCH, REFERENCE_LR = 16, 1e-4
LR = REFERENCE_LR * BATCH / REFERENCE_BATCH      # 2.5e-5 at batch 4
LR_BACKBONE = LR / 10                            # the 10x rule is DETR's, not the scaling rule's
WD, CLIP = 1e-4, 0.1

# 15,166 train images at batch 4 is 3,791 steps/epoch (drop_last=True). The one
# real measurement: 82 min for that epoch on MPS at 480px (docs/CUDA_5080.md S1) --
# not the "~75 min" an earlier revision of this comment guessed. 480 is also no
# longer the protocol; short_side is 616, which is 616^2/480^2 = 1.65x the pixels,
# so an MPS epoch at the protocol geometry EXTRAPOLATES to ~2.3h and 8 epochs to
# ~18h. That extrapolation is why MPS rows are non-reportable and the 5080 is the
# reference device (BENCHMARK.md S1); on the 5080 run the full recipe.
EPOCHS = 8 if DEVICE.type == "mps" else 50

print(f"batch={BATCH}  lr={LR:.2e}  backbone_lr={LR_BACKBONE:.2e}  epochs={EPOCHS}")

def make_optimizer(m=model):
    backbone = [p for n, p in m.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in m.named_parameters() if "backbone" not in n and p.requires_grad]
    return torch.optim.AdamW(
        [{"params": rest, "lr": LR}, {"params": backbone, "lr": LR_BACKBONE}],
        weight_decay=WD)

steps_per_epoch = len(train_loader)
total_steps = steps_per_epoch * EPOCHS

V.plot_lr_schedule(
    make_optimizer,
    lambda o: torch.optim.lr_scheduler.OneCycleLR(
        o, max_lr=[LR, LR_BACKBONE], total_steps=total_steps, pct_start=0.1),
    total_steps, group_names=["transformer+heads", "backbone"])
plt.show()
print(f"{EPOCHS} epochs x {steps_per_epoch} steps = {total_steps} steps")

# %% [markdown]
# ## 6. The training loop
#
# Written out rather than hidden behind `Trainer`, because every line here is a
# knob you will want to turn:
#
# * `labels=` triggers HF's internal matcher+loss (identical to ours, verified
#   above). Swap in `detr_loss(...)` if you want to modify the objective.
# * autocast: bf16 on CUDA. Off on MPS - fp16 DETR NaNs readily, and the win is
#   small on unified memory.
# * we log the three loss terms separately. When training stalls, *which* term
#   stalled tells you what to fix: `loss_ce` flat = label-space bug;
#   `loss_giou` flat = box-normalisation bug.

# %%
optimizer = make_optimizer()
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=[LR, LR_BACKBONE], total_steps=total_steps, pct_start=0.1)

use_amp = DEVICE.type == "cuda"
amp_dtype = torch.bfloat16
live = V.LiveLoss(every=max(10, steps_per_epoch // 4))

@torch.no_grad()
def val_loss(m, loader, max_batches=None):
    m.eval()
    acc = {"loss": 0.0, "loss_ce": 0.0, "loss_bbox": 0.0, "loss_giou": 0.0}
    n = 0
    for i, (pv, pm, tg) in enumerate(loader):
        if max_batches and i >= max_batches: break
        lab = [{"class_labels": t["class_labels"], "boxes": t["boxes"]}
               for t in to_detr_targets(tg, DEVICE)]
        o = m(pixel_values=pv.to(DEVICE), pixel_mask=pm.to(DEVICE), labels=lab)
        acc["loss"] += float(o.loss)
        for k in ("loss_ce", "loss_bbox", "loss_giou"):
            acc[k] += float(o.loss_dict[k])
        n += 1
    return {k: v / max(n, 1) for k, v in acc.items()}

CKPT = ROOT / "runs" / "detr"
CKPT.mkdir(parents=True, exist_ok=True)
best = float("inf")
t_start = time.perf_counter()

# Divergence guard. A too-hot LR makes the box head blow up while `loss_ce` keeps
# falling, so watching total loss alone will not catch it -- and on a 10-hour run
# you find out tomorrow. `loss_giou` is the sensitive term: track its floor and
# abort if the smoothed value climbs back above it by GIOU_TOLERANCE.
giou_floor = float("inf")
GIOU_TOLERANCE = 1.5
diverged = False

for epoch in range(EPOCHS):
    model.train()
    for pv, pm, tg in train_loader:
        lab = [{"class_labels": t["class_labels"], "boxes": t["boxes"]}
               for t in to_detr_targets(tg, DEVICE)]
        with torch.autocast(DEVICE.type, dtype=amp_dtype, enabled=use_amp):
            o = model(pixel_values=pv.to(DEVICE), pixel_mask=pm.to(DEVICE), labels=lab)

        optimizer.zero_grad(set_to_none=True)
        o.loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        scheduler.step()

        live.log(loss=float(o.loss),
                 loss_ce=float(o.loss_dict["loss_ce"]),
                 loss_bbox=float(o.loss_dict["loss_bbox"]),
                 loss_giou=float(o.loss_dict["loss_giou"]),
                 grad_norm=float(gnorm))

    vl = val_loss(model, val_loader, max_batches=25)
    live.log_val(loss=vl["loss"], loss_ce=vl["loss_ce"],
                 loss_bbox=vl["loss_bbox"], loss_giou=vl["loss_giou"])
    live.draw()

    elapsed = (time.perf_counter() - t_start) / 60
    lr_now = optimizer.param_groups[0]["lr"]

    # Memory, every epoch. An earlier MPS run finished epoch 1 correctly in 82 min
    # and then spent 11h42m making zero progress: the process had been evicted to
    # swap (87% of 8 GB used, 103 GB swapped out, 0% CPU). Nothing in the loss
    # curves showed it -- the curves simply stopped advancing. If this number
    # climbs epoch over epoch you are leaking and the run will die overnight.
    if DEVICE.type == "cuda":
        mem = f"  vram_peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB"
        torch.cuda.reset_peak_memory_stats()
    elif DEVICE.type == "mps":
        mem = f"  mps_alloc={torch.mps.current_allocated_memory()/2**30:.2f} GiB"
    else:
        mem = ""

    live.note(f"epoch {epoch+1}/{EPOCHS}  val_loss={vl['loss']:.4f}  lr={lr_now:.2e}{mem}  "
              f"elapsed={elapsed:.1f} min  "
              f"eta={elapsed / (epoch + 1) * (EPOCHS - epoch - 1):.0f} min")

    if vl["loss"] < best:
        best = vl["loss"]
        torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": best}, CKPT / "best.pt")

    giou_now = live._ema.get("loss_giou", float("inf"))
    giou_floor = min(giou_floor, giou_now)
    if giou_now > GIOU_TOLERANCE * giou_floor:
        diverged = True
        live.note(f"!! DIVERGED: smoothed loss_giou is {giou_now:.3f}, "
                  f"{giou_now / giou_floor:.2f}x its floor of {giou_floor:.3f}. "
                  f"The box head has blown up. Lower LR (currently {LR:.2e}) and restart; "
                  f"best.pt from epoch {epoch} is still on disk.")
        break

print(f"{'ABORTED' if diverged else 'done'} in {(time.perf_counter()-t_start)/60:.1f} min, "
      f"best val_loss {best:.4f}")

# %% [markdown]
# **Reading the curves.** `grad_norm` pinned at exactly 0.1 for many steps means
# clipping is binding constantly - the LR is too high. `loss_ce` dropping fast
# while `loss_giou` sits flat means the model has learned "there is damage
# here" but not where; that is normal for the first ~30% of training and
# alarming after that.

# %%
model.load_state_dict(torch.load(CKPT / "best.pt", map_location=DEVICE)["model"])
model.eval()
print("loaded best checkpoint")

# %% [markdown]
# ## 7. Evaluate through the shared harness
#
# This is the part Gemini's notebook never had, and without it the RF-DETR /
# YOLO26 comparison later is meaningless.
#
# Note the two rules baked into `cdlab.evaluate`:
#
# * **no score threshold** (`MIN_SCORE=0.001`). Cutting at 0.5 before mAP throws
#   away the low-confidence tail that COCOeval needs to trace the PR curve, and
#   costs you 10-20 apparent mAP points.
# * boxes are converted back into **original image coordinates** before scoring.

# %%
acc = E.DetectionAccumulator(maps.contiguous_to_cat)

with torch.inference_mode():
    for pv, pm, tg in val_loader:
        o = model(pixel_values=pv.to(DEVICE), pixel_mask=pm.to(DEVICE))
        sizes = [t["orig_size"].tolist() for t in tg]
        for b, res in enumerate(detr_decode(o.logits, o.pred_boxes, sizes)):
            acc.add(int(tg[b]["image_id"]), res["boxes"], res["scores"], res["labels"])

detr_res = E.evaluate("DETR-R50", acc, cfg["splits"]["valid"]["annotations"],
                      CLASS_NAMES, maps.contiguous_to_cat)
E.save_result(detr_res, ROOT / "runs" / "detr" / "metrics.json")
acc.save(ROOT / "runs" / "detr" / "predictions.json")

# %%
V.plot_pr_curves({"DETR-R50": detr_res}, iou=0.5)
plt.show()

# %% [markdown]
# ## 8. Look at what it predicts

# %%
def predict_batch(loader, n_images=6, score_thr=0.5):
    shown = []
    with torch.inference_mode():
        for pv, pm, tg in loader:
            o = model(pixel_values=pv.to(DEVICE), pixel_mask=pm.to(DEVICE))
            sizes = [t["size"].tolist() for t in tg]        # network frame, for overlaying on the tensor
            for b, r in enumerate(detr_decode(o.logits, o.pred_boxes, sizes)):
                keep = r["scores"] > score_thr
                shown.append((pv[b].cpu(), tg[b], {k: v[keep].cpu() for k, v in r.items()}))
                if len(shown) >= n_images:
                    return shown
    return shown

for img, tgt, pred in predict_batch(val_loader, n_images=4):
    V.compare_gt_pred(D.denormalize(img), tgt["boxes"], tgt["labels"],
                      pred["boxes"], pred["labels"], pred["scores"],
                      class_names=CLASS_NAMES)
    plt.show()

# %% [markdown]
# ## 9. Cross-attention: where did each query look?
#
# `output_attentions=True` gives the decoder's cross-attention over the encoder
# feature grid. Averaged over heads and reshaped to the backbone's spatial
# resolution, it shows the pixels each object query used.
#
# The classic DETR observation: queries attend to the **extremities** of an
# object - the edges of the dent, not its middle - because that is what pins
# down the box.
#
# We get the feature-map shape from a forward hook on the input projection
# rather than assuming stride 32.

# %%
feat_shape = {}
h_handle = model.model.input_projection.register_forward_hook(
    lambda m, i, o: feat_shape.update(hw=o.shape[-2:]))

pv, pm, tg = next(iter(val_loader))
with torch.inference_mode():
    o = model(pixel_values=pv.to(DEVICE), pixel_mask=pm.to(DEVICE), output_attentions=True)
h_handle.remove()

assert o.cross_attentions, (
    "cross_attentions is empty: this model was loaded with SDPA attention, which "
    "never materialises the attention matrix. Re-run the model-loading cell with "
    "ATTN = 'eager'."
)
fh, fw = feat_shape["hw"]
print("encoder feature grid:", (fh, fw), "from input", tuple(pv.shape[-2:]))
assert fh * fw == o.cross_attentions[-1].shape[-1], (
    f"feature grid {fh}x{fw}={fh*fw} does not match the attention width "
    f"{o.cross_attentions[-1].shape[-1]} -- the reshape below would silently scramble the map"
)

b = 0
sizes = [t["size"].tolist() for t in tg]
res = detr_decode(o.logits, o.pred_boxes, sizes)[b]
keep = (res["scores"] > 0.3).nonzero().flatten()
order = res["scores"][keep].argsort(descending=True)
keep = keep[order]

attn = o.cross_attentions[-1][b].mean(0)        # mean over heads -> [Q, H*W]
V.plot_cross_attention(D.denormalize(pv[b]), attn[keep], res["boxes"][keep].cpu(),
                       (fh, fw), res["labels"][keep].cpu(), res["scores"][keep].cpu(),
                       class_names=CLASS_NAMES)
plt.show()

# %% [markdown]
# ### Attention sharpens with depth
#
# Layer 1 of the decoder attends almost everywhere; layer 6 is tight on the
# object. That progression is the model iteratively refining its box.

# %%
q = int(keep[0])
fig, axes = plt.subplots(1, len(o.cross_attentions) + 1, figsize=(2.4 * (len(o.cross_attentions) + 1), 2.8))
V.draw_boxes(axes[0], D.denormalize(pv[b]), res["boxes"][[q]].cpu(), title=f"query {q}")
for L, a in enumerate(o.cross_attentions):
    axes[L + 1].imshow(a[b].mean(0)[q].reshape(fh, fw).cpu().numpy(), cmap="inferno")
    axes[L + 1].set_xticks([]); axes[L + 1].set_yticks([])
    axes[L + 1].set_title(f"dec layer {L+1}", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 10. Query specialisation
#
# Reproduce DETR's most-cited figure on your own data: run the whole val set,
# record where each of the 100 query slots puts its boxes. Each slot claims a
# region and a size range - the learned equivalent of anchors, except nobody
# designed them.

# %%
centers = [[] for _ in range(conf.num_queries)]
with torch.inference_mode():
    for pv_, pm_, tg_ in val_loader:
        o_ = model(pixel_values=pv_.to(DEVICE), pixel_mask=pm_.to(DEVICE))
        prob = o_.logits.softmax(-1)[..., :-1]
        sc, _ = prob.max(-1)
        for bi in range(pv_.shape[0]):
            for qi in (sc[bi] > 0.3).nonzero().flatten().tolist():
                cx, cy = o_.pred_boxes[bi, qi, :2].tolist()
                centers[qi].append((cx, cy))

centers = [np.array(c).reshape(-1, 2) for c in centers]
V.plot_query_specialization(centers, n_show=20, ncols=10)
plt.show()

active = sum(len(c) > 0 for c in centers)
print(f"{active}/{conf.num_queries} query slots ever fire on this dataset. "
      f"Far fewer than 100 -> num_queries could be reduced, which speeds up the decoder.")

# %% [markdown]
# ## 11. Backbone features, via a forward hook
#
# Hooks are the general-purpose way to get at anything inside a `nn.Module`
# without editing it. Useful far beyond this notebook.

# %%
# transformers moved this: in 4.x the backbone was a DetrConvModel wrapping a
# `.conv_encoder`; in 5.x `model.model.backbone` IS the DetrConvEncoder. Resolve
# it rather than hard-coding either path.
conv_encoder = getattr(model.model.backbone, "conv_encoder", model.model.backbone)

grabbed = {}
handles = [
    conv_encoder.register_forward_hook(
        lambda m, i, o: grabbed.update(backbone=o)),
    model.model.input_projection.register_forward_hook(
        lambda m, i, o: grabbed.update(projected=o.detach())),
]
with torch.inference_mode():
    model(pixel_values=pv[:1].to(DEVICE), pixel_mask=pm[:1].to(DEVICE))
for h in handles:
    h.remove()

V.plot_feature_maps(grabbed["projected"][0], n=16, title="input_projection output (what the encoder sees)")
plt.show()

# %% [markdown]
# ## 12. Which kind of wrong is it?
#
# A single mAP number tells you nothing actionable. This TIDE-style split does:
#
# * **cls** high -> right localisation, confused classes. Merge similar classes,
#   or add class-balanced sampling.
# * **loc** high -> found the damage, sloppy box. Train longer, raise input
#   resolution, or check your GIoU term.
# * **bkg** high -> hallucinating. Lower the score threshold you deploy at, or
#   add hard negatives.
# * **miss** high -> not detecting at all. The reflex is to blame the
#   small-object bucket and check `AP_s`; **do not do that here.** This export
#   has 1 COCO-small and 15 COCO-medium boxes in valid, so `AP_s`/`AP_m` are
#   arithmetic on a handful of boxes and cannot explain anything. Misses on this
#   dataset come from the **class tail** -- nine of 22 classes under 250 train
#   instances, several single-digit in valid -- so read `miss` against the
#   per-class AP50-vs-support plot below, and read `cls` next to it: a tail class
#   the model localises but names wrong lands in `cls`, one it never proposes
#   lands in `miss`, and the fixes differ (rebalance/merge vs. more recall).
# * **dupe** high -> the same damage detected twice. This is the number that
#   tests DETR's central claim. DETR has no NMS: duplicate suppression is
#   supposed to come *for free* from one-to-one Hungarian matching. If `dupe` is
#   non-trivial here, that mechanism is underfitting on your data, and it is a
#   direct, fair comparison point against YOLO26 in notebook 04.

# %%
totals = {"tp": 0, "dupe": 0, "cls": 0, "loc": 0, "bkg": 0, "miss": 0}
per_image = []
with torch.inference_mode():
    for pv_, pm_, tg_ in val_loader:
        o_ = model(pixel_values=pv_.to(DEVICE), pixel_mask=pm_.to(DEVICE))
        sizes = [t["size"].tolist() for t in tg_]
        for bi, r in enumerate(detr_decode(o_.logits, o_.pred_boxes, sizes)):
            e = E.classify_errors(r["boxes"], r["labels"], r["scores"],
                                  tg_[bi]["boxes"], tg_[bi]["labels"], score_thr=0.5)
            for k in totals: totals[k] += e[k]
            per_image.append((int(tg_[bi]["image_id"]), e))

fig, ax = plt.subplots(figsize=(7.5, 3.2))
ks = ["tp", "dupe", "cls", "loc", "bkg", "miss"]
bars = ax.bar(ks, [totals[k] for k in ks], color=[V.class_color(i) for i in range(len(ks))])
ax.bar_label(bars, fontsize=8)
ax.set_title("error breakdown at score>0.5 (TIDE-style)")
plt.tight_layout(); plt.show()
print(totals)
n_gt = totals["tp"] + totals["cls"] + totals["loc"] + totals["miss"]
print(f"duplicate rate: {totals['dupe'] / max(totals['tp'], 1):.1%} of true positives")
print(f"recall proxy  : {totals['tp'] / max(n_gt, 1):.1%}")

# %% [markdown]
# ### Is the error budget going where the data says it should?
#
# The dataset profile in notebook 01 forecast that **classification of the tail**,
# not localisation and not object size, is the binding constraint here. This is
# the cheapest check of that forecast: per-class AP50 against how much training
# supervision the class got. If the low-support classes are the ones near zero,
# the forecast held and the next experiment is a rebalancing / taxonomy one --
# not a resolution one.

# %%
sup = cfg.get("stats", {}).get("train_per_class", {})
n_sup = np.array([sup.get(c, 0) for c in CLASS_NAMES], dtype=float)
ap50_c = np.asarray(detr_res.per_class_ap50, dtype=float)

fig, ax = plt.subplots(figsize=(7.2, 3.6))
ok = n_sup > 0
ax.scatter(n_sup[ok], ap50_c[ok], s=26, color=V.class_color(0))
for i in np.where(ok)[0]:
    ax.annotate(CLASS_NAMES[i], (n_sup[i], ap50_c[i]), fontsize=6,
                textcoords="offset points", xytext=(4, 3))
ax.axvline(250, color="#C44E52", ls="--", lw=1)
ax.text(250, ax.get_ylim()[1], " 250 train instances", fontsize=7, color="#C44E52", va="top")
ax.set_xscale("log")
ax.set_xlabel("train instances for that class (log)")
ax.set_ylabel("val AP50")
ax.set_title("per-class AP50 vs train support -- the tail is the axis to work on")
ax.grid(alpha=0.25)
plt.tight_layout(); plt.show()

tail = ok & (n_sup < 250)
if tail.any():
    print(f"classes under 250 train instances: {int(tail.sum())}/{len(CLASS_NAMES)}, "
          f"mean AP50 {np.nanmean(ap50_c[tail]):.3f} vs {np.nanmean(ap50_c[ok & ~tail]):.3f} "
          "for the rest. Macro AP averages both with equal weight (notebook 01b, section 1).")

# %% [markdown]
# ### The worst images
#
# Always look at your failures directly. Half the time it's a label error.

# %%
worst = sorted(per_image, key=lambda x: -(x[1]["miss"] + x[1]["bkg"]))[:3]
id_to_idx = {img_id: k for k, img_id in enumerate(val_ds.ids)}
for img_id, e in worst:
    k = id_to_idx[img_id]
    img_t, tgt_t = val_ds[k]
    with torch.inference_mode():
        o_ = model(pixel_values=img_t[None].to(DEVICE))
    r = detr_decode(o_.logits, o_.pred_boxes, [img_t.shape[-2:]])[0]
    keep = r["scores"] > 0.5
    V.compare_gt_pred(D.denormalize(img_t), tgt_t["boxes"], tgt_t["labels"],
                      r["boxes"][keep].cpu(), r["labels"][keep].cpu(), r["scores"][keep].cpu(),
                      class_names=CLASS_NAMES, title=f"image {img_id}  {e}")
    plt.show()

# %% [markdown]
# ## 13. Latency, measured honestly
#
# With `sync()` before stopping the clock. Without it you are timing how fast
# Python queues kernels, not how fast they run.

# %%
sample = (pv[:1].to(DEVICE), pm[:1].to(DEVICE))
lat = E.benchmark_latency(lambda s: model(pixel_values=s[0], pixel_mask=s[1]), sample, DEVICE, n=30)
params = E.count_params(model)
print(lat, params)

(ROOT / "runs" / "detr" / "bench.json").write_text(json.dumps({
    "name": "DETR-R50", "latency": lat, "params": params,
    "AP50": detr_res.metrics["AP50"], "AP": detr_res.metrics["AP"],
    "short_side": SHORT_SIDE, "device": DEVICE.type}, indent=2))

# %% [markdown]
# ## Things worth trying from here
#
# Each of these is a one-line change and a real experiment:
#
# 1. `num_queries` 100 -> 20 in the config (you saw how few actually fire).
#    Faster decoder, and on sparse data usually no AP cost.
# 2. `conf.auxiliary_loss = True` - apply the loss at every decoder layer. This
#    is the biggest single convergence win for DETR on small datasets.
# 3. Swap in `SenseTime/deformable-detr`. Same API, multi-scale deformable
#    attention, converges in ~10x fewer epochs. This is the honest answer to
#    "DETR is slow to train".
# 4. Freeze the backbone entirely (`p.requires_grad = False`) for the first 5
#    epochs. This is standard <2k-image advice and **this split is 15,166
#    images**, so treat it as a speed knob (the backbone is ~60% of the
#    parameters) rather than an expected AP win. The per-class overfitting risk
#    here is on the tail, which freezing does not address.
# 5. Change `eos_coefficient` 0.1 -> 0.05 and watch precision/recall trade.
# 6. Replace the HF loss with your `detr_loss` and add a focal term for the
#    rare classes.
#
# Next: **03_rfdetr** - the 2026 production-grade DETR, evaluated through this
# same harness so the numbers are comparable.
