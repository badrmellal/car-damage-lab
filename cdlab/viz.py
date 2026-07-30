"""Everything visual. matplotlib only -- no seaborn, no hidden state."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patches

# A colourblind-safe qualitative ramp; cycles if you have more classes.
PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]


def class_color(idx: int) -> str:
    return PALETTE[int(idx) % len(PALETTE)]


def _finite(a: np.ndarray) -> np.ndarray:
    """Histograms raise on inf/nan. Degenerate boxes produce both."""
    a = np.asarray(a, dtype=float)
    keep = a[np.isfinite(a)]
    return keep if keep.size else np.zeros(1)


def to_numpy_image(img) -> np.ndarray:
    """Accept a CHW tensor, HWC array, or PIL image -> HWC uint8-ish float array."""
    if torch.is_tensor(img):
        a = img.detach().cpu()
        if a.ndim == 3 and a.shape[0] in (1, 3):
            a = a.permute(1, 2, 0)
        a = a.float().numpy()
        if a.max() > 1.5:
            a = a / 255.0
        return a.clip(0, 1)
    a = np.asarray(img)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    return a.clip(0, 1)


def draw_boxes(
    ax,
    img,
    boxes,
    labels=None,
    scores=None,
    class_names=None,
    title: str | None = None,
    lw: float = 1.8,
    style: str = "solid",
    color: str | None = None,
    fontsize: int = 8,
):
    """Draw XYXY boxes in absolute pixels onto `ax`."""
    ax.imshow(to_numpy_image(img))
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)

    if boxes is None or len(boxes) == 0:
        return ax
    boxes = boxes.detach().cpu().numpy() if torch.is_tensor(boxes) else np.asarray(boxes)
    if labels is not None:
        labels = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    if scores is not None:
        scores = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cls = int(labels[i]) if labels is not None else 0
        c = color or class_color(cls)
        ax.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, edgecolor=c, linewidth=lw, linestyle=style,
            )
        )
        if labels is not None or scores is not None:
            name = class_names[cls] if class_names is not None and cls < len(class_names) else str(cls)
            txt = name if scores is None else f"{name} {scores[i]:.2f}"
            ax.text(
                x1, max(y1 - 2, 8), txt,
                fontsize=fontsize, color="white",
                bbox=dict(facecolor=c, edgecolor="none", pad=1.0, alpha=0.85),
            )
    return ax


def show_samples(dataset, indices=None, n: int = 8, ncols: int = 4, class_names=None, figsize_unit=3.2):
    """Grid of dataset samples with ground-truth boxes."""
    if indices is None:
        indices = list(range(min(n, len(dataset))))
    nrows = math.ceil(len(indices) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * figsize_unit, nrows * figsize_unit))
    axes = np.atleast_1d(axes).ravel()
    for ax, idx in zip(axes, indices):
        img, tgt = dataset[idx]
        draw_boxes(ax, img, tgt["boxes"], tgt["labels"], class_names=class_names,
                   title=f"idx={idx} id={int(tgt['image_id'])} n={len(tgt['labels'])}")
    for ax in axes[len(indices):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def show_augmentations(dataset, idx: int, n: int = 8, ncols: int = 4, class_names=None):
    """Same image, n independent draws of the train transform.

    If the boxes ever drift off the object, your transform pipeline is broken.
    """
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 3.2))
    axes = np.atleast_1d(axes).ravel()
    for k, ax in enumerate(axes[:n]):
        img, tgt = dataset[idx]
        draw_boxes(ax, img, tgt["boxes"], tgt["labels"], class_names=class_names,
                   title=f"draw {k}  {tuple(img.shape[-2:])}  n={len(tgt['labels'])}")
    fig.suptitle(f"augmentation draws for sample {idx}", fontsize=11)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# dataset statistics
# --------------------------------------------------------------------------


def plot_dataset_stats(stats: dict, title: str = "dataset"):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    ax = axes[0, 0]
    names = list(stats["per_class"])
    counts = [stats["per_class"][n] for n in names]
    ax.barh(names[::-1], counts[::-1], color=[class_color(i) for i in range(len(names))][::-1])
    ax.set_title(f"boxes per class (imbalance {stats['imbalance_ratio']:.1f}x)")
    for i, v in enumerate(counts[::-1]):
        ax.text(v, i, f" {v}", va="center", fontsize=8)

    ax = axes[0, 1]
    areas = _finite(np.sqrt(np.array(stats["areas"])))
    ax.hist(areas, bins=50, color="#4C72B0")
    for thr, lab in [(32, "small|medium"), (96, "medium|large")]:
        ax.axvline(thr, color="#C44E52", ls="--", lw=1)
        ax.text(thr, ax.get_ylim()[1] * 0.9, f" {lab}", fontsize=7, color="#C44E52")
    ax.set_title("sqrt(box area) in px  -- COCO size buckets")
    ax.set_xlabel("px")

    ax = axes[1, 0]
    with np.errstate(divide="ignore"):
        ax.hist(_finite(np.log2(np.array(stats["aspects"]))), bins=50, color="#55A868")
    ax.axvline(0, color="k", lw=1)
    ax.set_title("log2(width / height)")

    ax = axes[1, 1]
    bpi = np.array(stats["boxes_per_image"])
    ax.hist(bpi, bins=np.arange(0, bpi.max() + 2) - 0.5, color="#8172B3")
    ax.set_title(f"boxes per image (max {bpi.max()}, {stats['empty_images']} empty)")
    ax.set_xlabel("count")

    sp = stats["size_split"]
    fig.suptitle(
        f"{title}: {stats['n_images']} images, {stats['n_boxes']} boxes  |  "
        f"small {sp['small']} / medium {sp['medium']} / large {sp['large']}",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# training curves
# --------------------------------------------------------------------------


@dataclass
class LiveLoss:
    """Redraws inline every `every` steps. Keeps its own history so you can
    replot or pickle it after the fact."""

    every: int = 20
    ema: float = 0.98
    history: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    _ema: dict[str, float] = field(default_factory=dict)
    step: int = 0
    # Lines that must survive the next redraw. `draw()` calls clear_output, so a
    # plain print() from the training loop is erased by the next in-epoch redraw
    # -- which is how a 13h run showed no epoch log at all while it died in swap.
    notes: list[str] = field(default_factory=list)

    def note(self, line: str) -> None:
        """Log a line that persists across redraws (epoch summaries, warnings)."""
        self.notes.append(line)
        print(line, flush=True)

    def log(self, **kwargs):
        self.step += 1
        for k, v in kwargs.items():
            v = float(v)
            self._ema[k] = v if k not in self._ema else self.ema * self._ema[k] + (1 - self.ema) * v
            self.history.setdefault(k, []).append((self.step, self._ema[k]))
        if self.step % self.every == 0:
            self.draw()

    def draw(self, figsize=(11, 3.2)):
        from IPython.display import clear_output

        keys = [k for k in self.history if not k.startswith("val_")]
        val_keys = [k for k in self.history if k.startswith("val_")]
        clear_output(wait=True)
        fig, axes = plt.subplots(1, max(len(keys), 1), figsize=figsize, squeeze=False)
        for ax, k in zip(axes[0], keys):
            xs, ys = zip(*self.history[k])
            ax.plot(xs, ys, color="#4C72B0", lw=1.4, label=k)
            vk = f"val_{k}"
            if vk in self.history:
                vxs, vys = zip(*self.history[vk])
                ax.plot(vxs, vys, color="#C44E52", lw=1.4, marker="o", ms=3, label=vk)
            ax.set_title(k, fontsize=9)
            ax.set_xlabel("step")
            ax.grid(alpha=0.25)
            if vk in self.history:
                ax.legend(fontsize=7)
        fig.tight_layout()
        plt.show()
        plt.close(fig)          # or the figure objects accumulate for the whole run
        for line in self.notes:  # replay the persistent log clear_output just wiped
            print(line)

    def log_val(self, step: int | None = None, **kwargs):
        s = self.step if step is None else step
        for k, v in kwargs.items():
            self.history.setdefault(f"val_{k}", []).append((s, float(v)))


def plot_lr_schedule(optimizer_factory, scheduler_factory, total_steps: int, group_names=None):
    """Dry-run the schedule before you commit an hour of compute to it."""
    opt = optimizer_factory()
    sch = scheduler_factory(opt)
    hist = [[] for _ in opt.param_groups]
    for _ in range(total_steps):
        for i, g in enumerate(opt.param_groups):
            hist[i].append(g["lr"])
        opt.step()
        sch.step()
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, h in enumerate(hist):
        name = group_names[i] if group_names else f"group {i}"
        ax.plot(h, label=name, color=class_color(i))
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("lr")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("learning-rate schedule (dry run)")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# predictions
# --------------------------------------------------------------------------


def compare_gt_pred(img, gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores,
                    class_names=None, title=""):
    """GT on the left, prediction on the right, overlay in the middle."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    draw_boxes(axes[0], img, gt_boxes, gt_labels, class_names=class_names, title="ground truth")
    draw_boxes(axes[1], img, pred_boxes, pred_labels, pred_scores, class_names=class_names, title="prediction")
    draw_boxes(axes[2], img, gt_boxes, gt_labels, class_names=class_names,
               title="overlay (dashed = GT)", style="--", color="#FFFFFF", lw=2.2)
    draw_boxes(axes[2], img, pred_boxes, pred_labels, pred_scores, class_names=class_names)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_score_distribution(scores_by_model: dict[str, np.ndarray], bins=40):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, (name, s) in enumerate(scores_by_model.items()):
        ax.hist(np.asarray(s), bins=bins, alpha=0.55, label=name, color=class_color(i))
    ax.set_xlabel("confidence")
    ax.set_title("raw detection confidence -- where would you put the threshold?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# DETR internals
# --------------------------------------------------------------------------


def plot_cost_matrix(cost: torch.Tensor, assignment, query_ids=None, title="Hungarian cost"):
    """cost: [num_queries, num_targets]. assignment: (row_idx, col_idx)."""
    c = cost.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(max(4, c.shape[1] * 0.9), 6))
    im = ax.imshow(c, aspect="auto", cmap="viridis")
    rows, cols = assignment
    ax.scatter(cols, rows, marker="s", s=90, facecolors="none", edgecolors="#FF3B30", linewidths=2,
               label="matched")
    ax.set_xlabel("target (ground-truth box)")
    ax.set_ylabel("query slot")
    ax.set_title(f"{title}\nred = the assignment linear_sum_assignment picked")
    if query_ids is not None:
        ax.set_yticks(range(len(query_ids)))
        ax.set_yticklabels(query_ids, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_cross_attention(img, attn: torch.Tensor, boxes, feat_shape, labels=None,
                         scores=None, class_names=None, max_objects: int = 6):
    """Where each kept query looked in the image.

    attn : [num_kept_queries, H*W] cross-attention from the last decoder layer,
           averaged over heads
    feat_shape : (H, W) of the backbone feature map
    """
    n = min(len(boxes), max_objects)
    if n == 0:
        return None
    fh, fw = feat_shape
    fig, axes = plt.subplots(1, n + 1, figsize=(3.1 * (n + 1), 3.4))
    draw_boxes(axes[0], img, boxes[:n], None if labels is None else labels[:n],
               None if scores is None else scores[:n], class_names=class_names, title="detections")
    for k in range(n):
        a = attn[k].detach().cpu().reshape(fh, fw).numpy()
        axes[k + 1].imshow(a, cmap="inferno")
        axes[k + 1].set_xticks([])
        axes[k + 1].set_yticks([])
        name = ""
        if labels is not None and class_names is not None:
            name = class_names[int(labels[k])]
        axes[k + 1].set_title(f"query attn #{k} {name}", fontsize=8)
    fig.suptitle("decoder cross-attention: the pixels each object query used", fontsize=10)
    fig.tight_layout()
    return fig


def plot_query_specialization(centers_per_query: list[np.ndarray], n_show: int = 20, ncols: int = 10):
    """The famous DETR figure: each object query learns its own slice of the
    image. centers_per_query[q] is an [n, 2] array of normalised (cx, cy)."""
    order = np.argsort([-len(c) for c in centers_per_query])[:n_show]
    nrows = math.ceil(len(order) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, q in zip(axes, order):
        c = centers_per_query[q]
        if len(c):
            ax.scatter(c[:, 0], c[:, 1], s=6, c=class_color(int(q)), alpha=0.6)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"q{q} ({len(c)})", fontsize=6)
    for ax in axes[len(order):]:
        ax.axis("off")
    fig.suptitle("object-query specialisation: predicted box centres per query slot", fontsize=10)
    fig.tight_layout()
    return fig


def plot_feature_maps(feats: torch.Tensor, n: int = 16, ncols: int = 8, title="backbone features"):
    """feats: [C, H, W] for one image. Shows the n highest-energy channels."""
    f = feats.detach().float().cpu()
    energy = f.flatten(1).abs().mean(1)
    idx = torch.argsort(energy, descending=True)[:n]
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, idx):
        ax.imshow(f[c].numpy(), cmap="magma")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"ch{int(c)}", fontsize=6)
    for ax in axes[len(idx):]:
        ax.axis("off")
    fig.suptitle(f"{title}  ({tuple(f.shape)})", fontsize=10)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------


def plot_pr_curves(results: dict, iou: float = 0.5, class_names=None):
    """results: {model_name: EvalResult}. One panel per class."""
    first = next(iter(results.values()))
    names = class_names or first.class_names
    ncols = min(4, len(names))
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.3, nrows * 3.0), squeeze=False)
    axes = axes.ravel()
    for k, name in enumerate(names):
        ax = axes[k]
        for m, (model, res) in enumerate(results.items()):
            rec, prec = res.pr_curve(k, iou=iou)
            ax.plot(rec, prec, lw=1.6, color=class_color(m), label=f"{model} AP={res.per_class_ap50[k]:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6)
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.suptitle(f"precision-recall @ IoU {iou}", fontsize=11)
    fig.tight_layout()
    return fig


def plot_model_comparison(results: dict, metrics=("AP", "AP50", "AP75", "APs", "APm", "APl")):
    fig, ax = plt.subplots(figsize=(1.5 * len(metrics) + 3, 3.6))
    n = len(results)
    width = 0.8 / n
    x = np.arange(len(metrics))
    for i, (name, res) in enumerate(results.items()):
        vals = [res.metrics.get(m, float("nan")) for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=name, color=class_color(i))
        ax.bar_label(bars, fmt="%.3f", fontsize=6, padding=1)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("mAP")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("model comparison (identical eval protocol)")
    fig.tight_layout()
    return fig


def plot_latency_vs_accuracy(rows: list[dict]):
    """rows: [{'name':..., 'ms':..., 'AP50':..., 'params_m':...}]

    `params_m` missing (or None) is drawn as a fixed-size hollow X labelled
    "params unknown", never as a filled marker sized like a 20M model: a
    default parameter count rendered as marker area is an invented measurement,
    and the reader has no way to see that it was invented.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for i, r in enumerate(rows):
        pm = r.get("params_m")
        known = pm is not None and np.isfinite(float(pm))
        if known:
            ax.scatter(r["ms"], r["AP50"], s=40 + 6 * float(pm), color=class_color(i), alpha=0.8)
            label = f"{r['name']}\n{pm}M"
        else:
            ax.scatter(r["ms"], r["AP50"], s=70, facecolors="none",
                       edgecolors=class_color(i), linewidths=1.6, marker="X")
            label = f"{r['name']}\nparams unknown"
        ax.annotate(label, (r["ms"], r["AP50"]), textcoords="offset points",
                    xytext=(8, 4), fontsize=8)
    ax.set_xlabel("latency per image (ms, median)")
    ax.set_ylabel("AP50")
    ax.grid(alpha=0.25)
    ax.set_title("speed / accuracy -- marker area = parameter count")
    fig.tight_layout()
    return fig
