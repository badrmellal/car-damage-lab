"""Photometric corruption robustness -- does the model survive a real phone photo?

Why this file exists: the val split of a Roboflow dataset is a curated set of
reasonably-exposed, reasonably-sharp images. A claim insurance adjuster does not
send those. They send a 900 kB JPEG shot at dusk, half of it a sun reflection off
the clearcoat, taken while walking. A model that wins on the clean split and
falls over on JPEG ringing is the wrong model to ship, and the clean table cannot
tell you that. This is also the axis most likely to actually separate a
transformer detector from a conv one, so it is worth measuring rather than
box-ticking.

WHAT THESE CORRUPTIONS ACTUALLY ATTACK ON THIS DATASET, because it is not what
the phrase "car damage" suggests. The labels here are PANEL-LEVEL --
`front-bumper-dent`, `doorouter-dent`, `bonnet-dent` -- so the box bounds the
whole panel and the median annotation covers ~26% of the frame (97% of boxes are
COCO-large; 1 valid box is COCO-small). Nothing here is a hairline feature that a
corruption can erase. The mechanism is the other one: a dent is read off
SHADING and a scratch off LOCAL CONTRAST, both of which are texture and edge
structure spread across a large region. JPEG quantisation, blur, low contrast and
glare all degrade exactly that structure while leaving the panel's silhouette
intact, so the model keeps a plausible box and loses the evidence that the panel
is damaged at all -- which shows up as class confusion and lost recall, not as
sloppy localisation. That is why the rows are photometric and why AP50 (not AP75)
is the key they are read at.

WHAT IS DELIBERATELY NOT HERE: geometric corruptions -- rotation, perspective,
shear, off-angle warps, elastic. They move the object in the image, so the
ground-truth box no longer bounds the object, and re-deriving an axis-aligned box
from a warped one inflates its area. With panel-sized boxes that inflation is
large in absolute pixels precisely because the box is large, and it lands on the
majority of the GT rather than on a thin tail. You would be measuring "how much
does AP drop when I also corrupt the labels". Every corruption in this module is
strictly per-pixel or per-neighbourhood: no corruption translates, warps or
resizes the image, so the boxes in the COCO json stay attached to the object and
`evaluate()` is reused verbatim.

THE CAVEAT ON THAT CLAIM, because it is not free: "the box still bounds the
object" is exact for the per-pixel rows (jpeg, brightness, contrast, noise,
glare, low_light) and only approximate for the two neighbourhood rows.
`gaussian_blur` at sigma 4.5 and `motion_blur` at 29 px -- both quoted at a
640 px short side -- spread an object's visible support by roughly +/-14 px
beyond its GT box. Measured against this GT that is mild, and the honest version
of the caveat is quantitative rather than alarming: the median valid box has a
~264 px short side, so +/-14 px is ~5% of it, and only the smallest few percent
of boxes (P5 short side ~87 px, i.e. ~16%) get close to a leak that matters. So
the blur rows are readable at their absolute values here, unlike on a dataset of
genuinely small objects. What still holds is the direction of the bias -- the
label stays right, its tightness degrades -- so quote the retention TREND
alongside severity 5, not instead of it.

WHAT THIS MEASURES, HONESTLY: robustness of each model *as trained by its own
package, default augmentation included*. `ultralytics` trains with HSV jitter and
blur by default; `cdlab.dataset.train_transforms` gives DETR photometric distort
but no blur; `rfdetr`'s recipe is whatever its trainer ships. A model that wins
the blur row may simply have trained on blur. Print each model's train-time
augmentation list next to its retention number and the confound becomes the
finding. Always publish absolute corrupted AP50 alongside retention -- retention
alone flatters a model that was bad when clean.

COST WARNING: this is ``len(corruptions) * len(severities)`` FULL evaluations of
the split, plus one clean evaluation, all on the same subset. The defaults
(9 corruptions x 3 severities) are 28 passes over the images -- on MPS with DETR
that is a coffee-and-lunch job on 1000 images. Use ``n_images`` to subsample with
a seeded ``numpy.random.Generator``; the subset is drawn once and reused for every
corruption, severity and model, and the clean baseline is recomputed on that same
subset so retention is a ratio between two numbers over identical images.

    from cdlab import robustness as R
    rep = R.evaluate_under_corruption(predict_fn, val_coco, "data/valid", maps,
                                      severities=(1, 3, 5), n_images=200, seed=0)
    print(rep.table())
    rep.save("runs/detr/robustness.json")
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import tempfile
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

from .coco import CocoData, LabelMaps
from .evaluate import (MIN_SCORE, DetectionAccumulator, EvalResult, NoDetections,
                       evaluate)
from .viz import _finite, class_color, draw_boxes

SEVERITIES: tuple[int, ...] = (1, 2, 3, 4, 5)

# Every length/radius below is quoted in pixels *at a 640px short side* and
# rescaled per image. Without that, a 4000px phone photo would be barely blurred
# while a 640px one is destroyed, and the row would be measuring image
# resolution rather than model robustness.
REFERENCE_SHORT_SIDE = 640


# --------------------------------------------------------------------------
# numpy / PIL plumbing
# --------------------------------------------------------------------------


def _as_pil(img) -> Image.Image:
    """Accept a PIL image, a path, an HWC array or a CHW tensor -> RGB PIL."""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (str, Path)):
        return Image.open(img).convert("RGB")
    a = np.asarray(img.detach().cpu() if hasattr(img, "detach") else img)
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[0] < a.shape[-1]:
        a = np.moveaxis(a, 0, -1)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    return Image.fromarray(a[:, :, :3], mode="RGB")


def _to_float(img: Image.Image) -> np.ndarray:
    """HWC float32 in [0, 1]. float32 not float64: these arrays get big."""
    return np.asarray(img, dtype=np.float32) / 255.0


def _to_pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def _scale_px(img: Image.Image, value: float) -> float:
    """Convert a length expressed at REFERENCE_SHORT_SIDE into this image's pixels."""
    return value * min(img.size) / REFERENCE_SHORT_SIDE


def _rng_or_default(rng: np.random.Generator | None) -> np.random.Generator:
    return np.random.default_rng(0) if rng is None else rng


def _directional_blur(a: np.ndarray, length_px: float, angle_deg: float) -> np.ndarray:
    """Average of the image shifted along one direction -- an exact line kernel.

    Done by shifting rather than by a 2D convolution because the kernel is a
    line: n shifted adds beat an n x n convolution, and PIL's ImageFilter.Kernel
    caps out at 5x5 which is far too short for a believable handshake smear.
    Edges are replicated (np.pad "edge"); wrapping with np.roll would smear the
    left bumper onto the right one.
    """
    n = max(int(round(length_px)), 1)
    if n < 2:
        return a
    if n % 2 == 0:
        n += 1
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    half = (n - 1) // 2
    offsets = [(int(round(t * dy)), int(round(t * dx))) for t in range(-half, half + 1)]
    pad = max(max(abs(oy), abs(ox)) for oy, ox in offsets)
    padded = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    h, w = a.shape[:2]
    acc = np.zeros_like(a)
    for oy, ox in offsets:
        acc += padded[pad + oy: pad + oy + h, pad + ox: pad + ox + w]
    return acc / len(offsets)


# --------------------------------------------------------------------------
# the corruptions
# --------------------------------------------------------------------------


def jpeg_compression(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    q = (75, 50, 30, 20, 12)[severity - 1]
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    # .convert() forces the lazy decode before the buffer goes out of scope.
    return Image.open(buf).convert("RGB")


def gaussian_blur(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    sigma = _scale_px(img, (0.7, 1.2, 2.0, 3.1, 4.5)[severity - 1])
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def motion_blur(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    length = _scale_px(img, (5, 9, 15, 21, 29)[severity - 1])
    # Handshake direction is arbitrary but must be reproducible: the caller
    # passes a Generator seeded from (seed, corruption, severity, image_id) so
    # every model sees the identical smear on the identical image.
    angle = float(_rng_or_default(rng).uniform(-30, 30))
    return _to_pil(_directional_blur(_to_float(img), length, angle))


def brightness_up(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    """Overexposure. Screen blend, not `a + delta`: clipping to white produces a
    hard-edged flat region that no camera makes, and detectors key on that edge."""
    d = (0.12, 0.22, 0.32, 0.44, 0.58)[severity - 1]
    a = _to_float(img)
    return _to_pil(1.0 - (1.0 - a) * (1.0 - d))


def brightness_down(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    """Underexposure only -- pure gain. Real low light also adds sensor noise;
    that combination is `low_light` below, kept separate so the two effects can
    be attributed."""
    g = (0.78, 0.62, 0.46, 0.32, 0.20)[severity - 1]
    return _to_pil(_to_float(img) * g)


def low_light(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    """Darkening plus shot noise, the way a phone sensor actually fails at dusk.

    Poisson noise is signal-dependent -- it is loudest in the mid-tones and dies
    in the blacks -- which is why it degrades the mid-tone shading gradient that
    makes a dent readable differently from the additive `gaussian_noise` row.
    """
    g = (0.78, 0.62, 0.46, 0.32, 0.20)[severity - 1]
    photons = (300.0, 160.0, 80.0, 40.0, 18.0)[severity - 1]
    a = _to_float(img) * g
    noisy = _rng_or_default(rng).poisson(np.clip(a, 0, 1) * photons) / photons
    return _to_pil(noisy)


def contrast(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    """Flat, hazy, washed-out -- what a wet or dusty panel photographs like."""
    f = (0.75, 0.6, 0.45, 0.32, 0.20)[severity - 1]
    a = _to_float(img)
    # Pull toward the luminance mean, one scalar for the whole image, so hue is
    # untouched; a per-channel mean would also desaturate and confound the row.
    mid = float((a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).mean())
    return _to_pil((a - mid) * f + mid)


def gaussian_noise(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    sigma = (0.04, 0.07, 0.11, 0.16, 0.24)[severity - 1]
    a = _to_float(img)
    return _to_pil(a + _rng_or_default(rng).normal(0.0, sigma, a.shape).astype(np.float32))


def glare(img: Image.Image, severity: int, rng: np.random.Generator | None = None):
    """Specular highlight on glossy paint -- the corruption this dataset deserves.

    Clearcoat is a mirror. Photograph a damaged panel outdoors and you get a
    blown-out anisotropic streak where the sky reflects, plus a veiling haze
    around it that lifts the blacks. The haze is the part that matters: it
    crushes local contrast across a wide region, and local contrast is what
    carries both cues these labels depend on -- the shading gradient that
    distinguishes a dented panel from a straight one, and the bright/dark edge
    pair of a scrape on it. The panel outline survives, so the box stays easy and
    the *damage evidence* is what the corruption removes. Two components:

      hot core   : rotated anisotropic Gaussian, screen-blended toward white,
                   elongated because a highlight stretches along panel curvature
      veiling    : a much wider, weaker lift toward white, applied as a mix

    Placed in the upper half by default (sun and overhead lighting reflect off
    hoods and roofs, which sit high in a walk-around photo), with the position,
    orientation and elongation drawn from `rng` so a model cannot memorise one
    fixed blob -- but reproducibly, so every model gets the same blob.
    """
    peak, radius = ((0.30, 0.16), (0.45, 0.21), (0.60, 0.27), (0.75, 0.34), (0.88, 0.42))[severity - 1]
    g = _rng_or_default(rng)
    a = _to_float(img)
    h, w = a.shape[:2]
    short = min(h, w)

    # coordinates normalised by the SHORT side so the blob is round, not
    # stretched by the image aspect ratio
    ys = (np.arange(h, dtype=np.float32)[:, None] - g.uniform(0.10, 0.55) * h) / short
    xs = (np.arange(w, dtype=np.float32)[None, :] - g.uniform(0.15, 0.85) * w) / short

    theta = float(g.uniform(0, np.pi))
    ct, st = math.cos(theta), math.sin(theta)
    u = xs * ct + ys * st
    v = -xs * st + ys * ct
    elong = float(g.uniform(1.8, 3.6))  # highlights streak, they are not discs

    d2 = (u / (radius * elong)) ** 2 + (v / radius) ** 2
    core = np.exp(-0.5 * d2).astype(np.float32)
    veil = np.exp(-0.5 * d2 / 9.0).astype(np.float32)  # 3x wider, same centre

    out = 1.0 - (1.0 - a) * (1.0 - (peak * core)[:, :, None])
    lift = (0.35 * peak * veil)[:, :, None]
    out = out * (1.0 - lift) + lift
    return _to_pil(out)


@dataclass(frozen=True)
class Corruption:
    """One corruption, its severity ladder, and why a car photo would have it.

    `levels` is only used for plot captions -- it is the human-readable knob at
    severities 1..5, so a reader can see "JPEG q=30" rather than "severity 3".
    """

    name: str
    fn: Callable[[Image.Image, int, np.random.Generator | None], Image.Image]
    why: str
    levels: tuple
    stochastic: bool = False

    def __call__(self, img, severity: int, rng: np.random.Generator | None = None) -> Image.Image:
        if severity == 0:
            return _as_pil(img)
        if severity not in SEVERITIES:
            raise ValueError(f"{self.name}: severity must be 0 (clean) or one of {SEVERITIES}, got {severity}")
        return self.fn(_as_pil(img), severity, rng)

    def caption(self, severity: int) -> str:
        if severity == 0:
            return "clean"
        return f"{self.name} s{severity} ({self.levels[severity - 1]})"


CORRUPTIONS: dict[str, Corruption] = {
    c.name: c
    for c in [
        Corruption("jpeg_compression", jpeg_compression,
                   "messaging apps and claim portals re-encode; 8x8 quantisation flattens the "
                   "low-amplitude shading and texture across a panel, which is the dent cue",
                   ("q75", "q50", "q30", "q20", "q12")),
        Corruption("gaussian_blur", gaussian_blur,
                   "autofocus missed, or the adjuster was too close to the panel",
                   ("sigma 0.7", "sigma 1.2", "sigma 2.0", "sigma 3.1", "sigma 4.5")),
        Corruption("motion_blur", motion_blur,
                   "photographed while walking around the vehicle",
                   ("5px", "9px", "15px", "21px", "29px"), stochastic=True),
        Corruption("brightness_up", brightness_up,
                   "direct sun on a light-coloured panel; overexposure erases the shading cue that "
                   "makes a dent a dent",
                   ("+0.12", "+0.22", "+0.32", "+0.44", "+0.58")),
        Corruption("brightness_down", brightness_down,
                   "underground car park, dusk, or the vehicle's own shadow",
                   ("x0.78", "x0.62", "x0.46", "x0.32", "x0.20")),
        Corruption("low_light", low_light,
                   "dusk with sensor shot noise -- darkening and noise arriving together, "
                   "which is how it actually happens",
                   ("300 ph", "160 ph", "80 ph", "40 ph", "18 ph"), stochastic=True),
        Corruption("contrast", contrast,
                   "overcast flat light, wet or dusty paint",
                   ("x0.75", "x0.60", "x0.45", "x0.32", "x0.20")),
        Corruption("gaussian_noise", gaussian_noise,
                   "high ISO, or an aggressive denoiser's leftovers",
                   ("s0.04", "s0.07", "s0.11", "s0.16", "s0.24"), stochastic=True),
        Corruption("glare", glare,
                   "specular reflection on clearcoat -- the failure mode unique to photographing "
                   "cars; it veils a large region's shading, so the panel is still visible and the "
                   "evidence that it is damaged is not",
                   ("0.30", "0.45", "0.60", "0.75", "0.88"), stochastic=True),
    ]
}

DEFAULT_CORRUPTIONS: tuple[str, ...] = tuple(CORRUPTIONS)
# 3 rungs, not 5: severity 2 and 4 buy interpolation, not information, and each
# one costs a full pass over the split for every model.
DEFAULT_SEVERITIES: tuple[int, ...] = (1, 3, 5)


def corrupt(img, name: str, severity: int, rng: np.random.Generator | None = None) -> Image.Image:
    """Apply one named corruption. severity 0 returns the image untouched."""
    if name not in CORRUPTIONS:
        raise KeyError(f"unknown corruption {name!r}; have {sorted(CORRUPTIONS)}")
    return CORRUPTIONS[name](img, severity, rng)


def corruption_rng(seed: int, name: str, severity: int, image_id: int) -> np.random.Generator:
    """Deterministic per-(corruption, severity, image) Generator.

    Every model must see byte-identical corrupted pixels, otherwise part of the
    measured gap is just a different noise draw. Deriving the stream from the
    identifiers rather than advancing one global Generator also makes the result
    independent of iteration order, so subsampling or resuming cannot change it.
    zlib.crc32 rather than hash(): Python's str hash is salted per process.
    """
    return np.random.default_rng([seed, zlib.crc32(name.encode()), severity, int(image_id)])


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------


@dataclass
class RobustnessReport:
    """Clean vs corrupted AP for one model, over one fixed subset of images.

    `metrics[corruption][severity]` is the full COCO metric dict; `results` holds
    the live EvalResult objects when the report was just computed and is empty
    when it was loaded from disk (the precision tensor is not serialised).
    """

    model: str
    clean_metrics: dict[str, float]
    metrics: dict[str, dict[int, dict[str, float]]]
    image_ids: list[int]
    severities: tuple[int, ...]
    train_augmentations: list[str] = field(default_factory=list)
    seed: int = 0
    # GT boxes per class ON THIS SUBSET. Without it there is no way to see that
    # a uniform subsample dropped a rare class entirely, which silently shrinks
    # the class set every AP here is macro-averaged over -- see
    # `subsample_image_ids`.
    class_support: dict[str, int] = field(default_factory=dict)
    clean_result: EvalResult | None = field(default=None, repr=False)
    results: dict[str, dict[int, EvalResult]] = field(default_factory=dict, repr=False)

    # -- accessors ---------------------------------------------------------

    @property
    def corruptions(self) -> list[str]:
        return list(self.metrics)

    @property
    def image_signature(self) -> str:
        """Short hash of the evaluated image id set.

        Two reports are only comparable if this matches. `n_images` is not
        enough: two disjoint 200-image draws from the same split both print
        "200".
        """
        blob = ",".join(str(int(i)) for i in sorted(self.image_ids)).encode()
        return hashlib.sha256(blob).hexdigest()[:10]

    @property
    def unscored_classes(self) -> list[str]:
        """Classes with no GT on this subset -- COCOeval leaves them at -1 and
        `evaluate()` records NaN, so they are missing from every AP below."""
        return [c for c, n in self.class_support.items() if n == 0]

    def clean(self, key: str = "AP50") -> float:
        """The baseline, measured on THIS subset -- not the number in metrics.json."""
        return float(self.clean_metrics.get(key, float("nan")))

    def metric(self, corruption: str, severity: int, key: str = "AP50") -> float:
        """severity 0 means the clean baseline on the same subset."""
        if severity == 0:
            return self.clean(key)
        return float(self.metrics[corruption][severity].get(key, float("nan")))

    def retention(self, corruption: str, severity: int, key: str = "AP50") -> float:
        """Corrupted metric as a fraction of the clean one on the SAME images.

        Undefined (nan) when the clean value is ~0: a ratio against noise is not
        a robustness statement, and 0.01/0.008 = 1.25 would print as "125%
        retained".
        """
        base = self.metric(corruption, 0, key)
        if not np.isfinite(base) or base < 1e-3:
            return float("nan")
        return self.metric(corruption, severity, key) / base

    def curve(self, corruption: str, key: str = "AP50", relative: bool = False):
        """(severities including 0, values) ready to plot."""
        xs = [0, *self.severities]
        if relative:
            ys = [1.0] + [self.retention(corruption, s, key) for s in self.severities]
        else:
            ys = [self.metric(corruption, s, key) for s in xs]
        return np.array(xs, dtype=float), np.array(ys, dtype=float)

    def mean_retention(self, corruption: str, key: str = "AP50") -> float:
        vals = [self.retention(corruption, s, key) for s in self.severities]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def mcr(self, key: str = "AP50") -> float:
        """Mean corruption robustness: retention averaged over severities, then
        over corruptions. Equal weight per corruption regardless of how many
        severities ran, so adding a rung to one row cannot reweight the summary.
        """
        vals = [self.mean_retention(c, key) for c in self.metrics]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def mean_corrupted(self, key: str = "AP50") -> float:
        """Absolute mean corrupted metric. Always publish this next to mCR --
        retention alone flatters a model that scored badly when clean."""
        vals = [self.metric(c, s, key) for c in self.metrics for s in self.severities]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    # -- output ------------------------------------------------------------

    def rows(self, key: str = "AP50") -> list[dict]:
        """Flat records, one per (corruption, severity) -- for README generation."""
        out = []
        for c in self.metrics:
            for s in self.severities:
                out.append({
                    "model": self.model,
                    "corruption": c,
                    "severity": s,
                    "level": CORRUPTIONS[c].levels[s - 1] if c in CORRUPTIONS else "",
                    key: self.metric(c, s, key),
                    f"clean_{key}": self.metric(c, 0, key),
                    "retention": self.retention(c, s, key),
                })
        return out

    def table(self, key: str = "AP50") -> str:
        w = max((len(c) for c in self.metrics), default=12) + 2
        head = (f"== {self.model}: {key} under corruption "
                f"({len(self.image_ids)} images, image set {self.image_signature}, "
                f"seed {self.seed}) ==")
        lines = [head, f"  clean {key} = {self.clean(key):.4f}"]
        lines.append("  " + "corruption".ljust(w) + "  ".join(f"s{s}".rjust(15) for s in self.severities))
        for c in self.metrics:
            cells = []
            for s in self.severities:
                cells.append(f"{self.metric(c, s, key):.4f} ({self.retention(c, s, key) * 100:5.1f}%)".rjust(15))
            lines.append("  " + c.ljust(w) + "  ".join(cells))
        lines.append(f"  mCR({key}) = {self.mcr(key) * 100:.1f}%   "
                     f"mean corrupted {key} = {self.mean_corrupted(key):.4f}")
        if self.class_support:
            scored = [c for c, n in self.class_support.items() if n > 0]
            lines.append("  GT support on this subset: "
                         + ", ".join(f"{c}={n}" for c, n in self.class_support.items()))
            if self.unscored_classes:
                lines.append(
                    f"  !! {len(self.unscored_classes)} class(es) have NO GT here "
                    f"({', '.join(self.unscored_classes)}): every {key} above is macro-averaged "
                    f"over {len(scored)} classes, NOT the {len(self.class_support)} the headline "
                    "table averages over. Retention ratios stay valid; the absolute numbers are "
                    "not comparable to the main table."
                )
        if self.train_augmentations:
            lines.append(f"  train-time augmentation: {', '.join(self.train_augmentations)}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "seed": self.seed,
            "n_images": len(self.image_ids),
            "image_ids": self.image_ids,
            "image_signature": self.image_signature,
            "severities": list(self.severities),
            "train_augmentations": self.train_augmentations,
            "class_support": self.class_support,
            "unscored_classes": self.unscored_classes,
            "clean_metrics": self.clean_metrics,
            # json keys must be strings; from_dict casts them back
            "metrics": {c: {str(s): m for s, m in per.items()} for c, per in self.metrics.items()},
            "summary": {
                "mCR_AP50": self.mcr("AP50"),
                "mean_corrupted_AP50": self.mean_corrupted("AP50"),
                "clean_AP50": self.clean("AP50"),
            },
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "RobustnessReport":
        return cls(
            model=d["model"],
            clean_metrics=d["clean_metrics"],
            metrics={c: {int(s): m for s, m in per.items()} for c, per in d["metrics"].items()},
            image_ids=list(d.get("image_ids", [])),
            severities=tuple(d["severities"]),
            train_augmentations=list(d.get("train_augmentations", [])),
            seed=int(d.get("seed", 0)),
            class_support={str(k): int(v) for k, v in (d.get("class_support") or {}).items()},
        )


def load_report(path: str | Path) -> RobustnessReport:
    return RobustnessReport.from_dict(json.loads(Path(path).read_text()))


def subsample_image_ids(coco_data: CocoData, n: int | None, seed: int = 0) -> list[int]:
    """Seeded subset, sorted so the order is a property of the seed alone.

    UNIFORM, not class-stratified, and that has a consequence worth stating: on
    an imbalanced dataset a 200-of-1000 draw can contain zero instances of a
    rare class. COCOeval then leaves that class's precision at -1, `evaluate()`
    records NaN, and the resulting AP is a macro-average over a SMALLER class
    set than the headline table's -- the two absolute numbers stop being
    comparable even though both are called "AP50". Retention ratios are
    unaffected, because numerator and denominator lose the same class.

    `class_support_on_subset` measures it, and `evaluate_under_corruption`
    stores the counts on the report and warns when a class comes up empty.
    Stratifying is deliberately NOT done here: it would make the corruption
    subset a different sampling distribution from the full split, which is a
    worse confound than the one it fixes.
    """
    ids = coco_data.image_ids
    if n is None or n >= len(ids):
        return list(ids)
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(np.asarray(ids), size=n, replace=False))


def class_support_on_subset(coco_data: CocoData, maps: LabelMaps,
                            image_ids: Sequence[int]) -> dict[str, int]:
    """GT boxes per class name over `image_ids`. Crowd boxes included (COCOeval
    counts them in `npig` only when they are not ignored; this is a support
    indicator, not the evaluation denominator)."""
    support = {name: 0 for name in maps.names}
    for img_id in image_ids:
        for ann in coco_data.anns_by_image.get(int(img_id), []):
            cid = maps.cat_to_contiguous.get(int(ann["category_id"]))
            if cid is not None:
                support[maps.names[cid]] += 1
    return support


def _write_subset_gt(coco_data: CocoData, image_ids: Sequence[int], out_path: Path) -> Path:
    """Ground truth restricted to `image_ids`.

    Mandatory when subsampling: COCOeval scores every image in the GT file, so
    feeding predictions for 200 of 1000 images against the full GT counts the
    other 800 as pure misses and collapses AP by 5x. The failure is silent --
    you just get a small number.
    """
    keep = set(int(i) for i in image_ids)
    raw = coco_data.raw
    subset = {
        "images": [im for im in raw.get("images", []) if int(im["id"]) in keep],
        "annotations": [a for a in raw.get("annotations", []) if int(a["image_id"]) in keep],
        "categories": raw.get("categories", []),
    }
    for optional in ("info", "licenses"):
        if optional in raw:
            subset[optional] = raw[optional]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(subset))
    return out_path


def _run_one_pass(
    predict_fn,
    coco_data: CocoData,
    image_dir: Path,
    image_ids: Sequence[int],
    maps: LabelMaps,
    gt_json: Path,
    name: str,
    corruption: str | None,
    severity: int,
    seed: int,
    cache_dir: Path | None,
) -> tuple[dict[str, float], EvalResult | None, DetectionAccumulator]:
    """One full pass over the subset at one (corruption, severity)."""
    acc = DetectionAccumulator(maps.contiguous_to_cat)
    for img_id in image_ids:
        pil = Image.open(image_dir / coco_data.images[img_id]["file_name"]).convert("RGB")
        if corruption is not None and severity > 0:
            rng = corruption_rng(seed, corruption, severity, img_id)
            if cache_dir is not None:
                # PNG, never JPEG: re-encoding a corrupted image as JPEG would
                # silently stack a second, uncontrolled jpeg_compression on top
                # of every other row.
                #
                # The SEED is in the path. Four of these corruptions are
                # stochastic, so pixels cached under seed 0 are not the pixels
                # seed 1 asks for; a seedless key would silently serve the old
                # draw and quietly break the per-(seed, corruption, severity,
                # image) determinism this module promises.
                cached = cache_dir / f"seed{seed}" / corruption / f"s{severity}" / f"{img_id}.png"
                if cached.exists():
                    pil = Image.open(cached).convert("RGB")
                else:
                    pil = corrupt(pil, corruption, severity, rng)
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    pil.save(cached)
            else:
                pil = corrupt(pil, corruption, severity, rng)
        # Photometric corruptions do not resize, so predictions come back in the
        # original image frame and no box rescaling is needed here.
        boxes, scores, labels = predict_fn(pil)
        acc.add(img_id, boxes, scores, labels)

    try:
        res = evaluate(name, acc, gt_json, maps.names, maps.contiguous_to_cat, verbose=False)
    except NoDetections:
        # ONLY this exception. "nothing survived MIN_SCORE" at severity 5 is a
        # real result -- the model detects nothing -- and recording zeros beats
        # aborting a 25-pass job. But `loadRes` and `COCOeval` also raise plain
        # ValueError on malformed result entries, and publishing that as a
        # genuine "detected nothing" row would be a fabricated number. Those
        # propagate.
        zeros = {k: 0.0 for k in ("AP", "AP50", "AP75", "APs", "APm", "APl",
                                  "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")}
        return zeros, None, acc
    return res.metrics, res, acc


def check_predict_fn_contract(
    accumulator: DetectionAccumulator, n_images: int, model_name: str = "model",
) -> list[str]:
    """Look for the signature of a `predict_fn` that pre-thresholded its output.

    This is the one place in the repo where the `MIN_SCORE` protocol is reachable
    through an unguarded user callback, and getting it wrong is invisible:
    `DetectionAccumulator.add` filters scores BELOW `MIN_SCORE` and cannot tell
    that a caller already removed everything below 0.25. Every robustness number
    would then be a thresholded mAP with no symptom other than being low.

    Two cheap tells, both on the clean pass:
      * the smallest score in the whole pass sits far above `MIN_SCORE` --
        nothing else produces a hard floor at 0.25 / 0.5 / 0.9
      * detections per image are in single digits, where a raw decode gives
        100 (DETR: 100 queries, RF-DETR: 300, YOLO before NMS: thousands)

    Returns a list of human-readable problems; empty means nothing suspicious.
    """
    scores = np.asarray([r["score"] for r in accumulator.results], dtype=float)
    problems: list[str] = []
    if scores.size == 0:
        return problems
    per_image = scores.size / max(n_images, 1)
    lowest = float(scores.min())
    if lowest > 100 * MIN_SCORE:
        problems.append(
            f"{model_name}: the lowest score in the clean pass is {lowest:.4f}, "
            f"{lowest / MIN_SCORE:.0f}x MIN_SCORE={MIN_SCORE}. predict_fn looks PRE-THRESHOLDED "
            "(ultralytics predict() defaults to conf=0.25; HF DETR post-processors commonly "
            "default to 0.5 or 0.9). COCOeval needs the low-confidence tail to trace the PR "
            "curve -- every AP here is a thresholded mAP until you pass conf/threshold=0.001."
        )
    if per_image < 10 and lowest > 10 * MIN_SCORE:
        problems.append(
            f"{model_name}: {per_image:.1f} detections/image on the clean pass with a score floor "
            f"of {lowest:.4f}. A raw decode returns up to MAX_DETS=100 per image; this looks like "
            "a confidence filter or a top-k inside predict_fn."
        )
    return problems


def evaluate_under_corruption(
    predict_fn: Callable[[Image.Image], tuple],
    coco_data: CocoData,
    image_dir: str | Path,
    maps: LabelMaps,
    corruptions: Iterable[str] = DEFAULT_CORRUPTIONS,
    severities: Iterable[int] = DEFAULT_SEVERITIES,
    model_name: str = "model",
    n_images: int | None = None,
    seed: int = 0,
    train_augmentations: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    work_dir: str | Path | None = None,
    check_contract: bool = True,
    verbose: bool = True,
) -> RobustnessReport:
    """Run the clean split and every (corruption, severity) through `evaluate()`.

    predict_fn : callable(PIL.Image) -> (boxes_xyxy, scores, labels).

                 **The full protocol, because a closure written the obvious way
                 breaks it silently.** Boxes are xyxy in the ORIGINAL image pixel
                 frame (these corruptions never resize, so no rescaling is
                 needed here); labels are contiguous ids; and scores must be the
                 RAW, UNTHRESHOLDED tail --

                   * return everything down to `MIN_SCORE` = 0.001. Do NOT apply
                     a confidence filter of your own. `ultralytics`'
                     `predict()` defaults to `conf=0.25` and HuggingFace's
                     `post_process_object_detection` is usually called with
                     `threshold=0.5` or `0.9`; both silently truncate the
                     precision-recall curve and cost 10-30 mAP points with no
                     error anywhere. Pass `conf=0.001` / `threshold=0.001`.
                   * up to 100 detections per image (`MAX_DETS`);
                     `DetectionAccumulator` enforces the cap, so just hand over
                     what the decoder produced.
                   * `DetectionAccumulator.add` filters scores *below*
                     `MIN_SCORE` and therefore cannot detect a caller who
                     already thresholded. `check_contract=True` runs
                     `check_predict_fn_contract` on the clean pass and warns on
                     the tell-tale signs; it is a heuristic, not a guarantee.

    maps       : LabelMaps, for `names` and `contiguous_to_cat`.
    n_images   : subsample size. The subset is drawn once with a seeded
                 Generator and reused for the clean pass and every corruption,
                 so retention is a ratio over identical images. Pass the same
                 seed for every model or you are comparing image subsets AND
                 different noise draws -- `seed` drives both. The report carries
                 `image_signature`; `check_reports_comparable` verifies it.

    Cost: (len(corruptions) * len(severities) + 1) passes over the subset. The
    clean pass is recomputed here rather than taken from `runs/<model>/` on
    purpose -- the clean number in metrics.json was measured on the whole split
    and dividing by it would mix two image sets into one ratio.
    """
    image_dir = Path(image_dir)
    corruptions = list(corruptions)
    severities = tuple(int(s) for s in severities)
    unknown = [c for c in corruptions if c not in CORRUPTIONS]
    if unknown:
        raise KeyError(f"unknown corruptions {unknown}; have {sorted(CORRUPTIONS)}")
    if any(s not in SEVERITIES for s in severities):
        raise ValueError(f"severities must be within {SEVERITIES}, got {severities}")

    image_ids = subsample_image_ids(coco_data, n_images, seed)
    work = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="cdlab_robust_"))
    gt_json = _write_subset_gt(coco_data, image_ids, work / "gt_subset.json")
    cache = Path(cache_dir) if cache_dir is not None else None

    total = len(corruptions) * len(severities) + 1
    if verbose:
        print(f"[robustness] {model_name}: {total} evaluations x {len(image_ids)} images "
              f"({len(corruptions)} corruptions x {len(severities)} severities + clean)")

    support = class_support_on_subset(coco_data, maps, image_ids)
    empty = [c for c, n in support.items() if n == 0]
    if empty:
        msg = (f"{model_name}: the {len(image_ids)}-image subsample (seed {seed}) contains no GT "
               f"for {empty}. COCOeval leaves those classes unscored, so every AP in this report "
               f"is macro-averaged over {len(support) - len(empty)} of {len(support)} classes and "
               "its absolute value is NOT comparable to the headline table (retention ratios are "
               "unaffected). Raise n_images.")
        warnings.warn(msg, stacklevel=2)
        if verbose:
            print(f"[robustness] WARNING {msg}")

    clean_metrics, clean_res, clean_acc = _run_one_pass(
        predict_fn, coco_data, image_dir, image_ids, maps, gt_json,
        f"{model_name}/clean", None, 0, seed, None,
    )
    if check_contract:
        for problem in check_predict_fn_contract(clean_acc, len(image_ids), model_name):
            warnings.warn(problem, stacklevel=2)
            if verbose:
                print(f"[robustness] WARNING {problem}")
    if verbose:
        print(f"  clean            AP50={clean_metrics['AP50']:.4f}")

    metrics: dict[str, dict[int, dict[str, float]]] = {}
    results: dict[str, dict[int, EvalResult]] = {}
    for c in corruptions:
        metrics[c], results[c] = {}, {}
        for s in severities:
            m, res, _ = _run_one_pass(
                predict_fn, coco_data, image_dir, image_ids, maps, gt_json,
                f"{model_name}/{c}@{s}", c, s, seed, cache,
            )
            metrics[c][s] = m
            if res is not None:
                results[c][s] = res
            if verbose:
                base = clean_metrics["AP50"]
                ret = m["AP50"] / base * 100 if base >= 1e-3 else float("nan")
                print(f"  {c:<17s} s{s}  AP50={m['AP50']:.4f}  ({ret:5.1f}% retained)")

    report = RobustnessReport(
        model=model_name,
        clean_metrics=clean_metrics,
        metrics=metrics,
        image_ids=[int(i) for i in image_ids],
        severities=severities,
        train_augmentations=list(train_augmentations),
        seed=seed,
        class_support=support,
        clean_result=clean_res,
        results=results,
    )
    if verbose:
        print(f"[robustness] {model_name}: mCR(AP50) = {report.mcr() * 100:.1f}%  "
              f"mean corrupted AP50 = {report.mean_corrupted():.4f}")
    return report


def check_reports_comparable(reports: dict[str, RobustnessReport]) -> list[str]:
    """Problems that make two RobustnessReports un-plottable on shared axes.

    `evaluate_under_corruption` drives BOTH the image subsample and the
    corruption RNG from one `seed`, so two models run with different seeds see a
    different image subset *and* a different noise draw. Plotted side by side
    that difference reads as a model gap. `n_images` cannot catch it -- two
    disjoint 200-image draws both print 200 -- so compare the id sets, the
    severity ladders and the per-class support.
    """
    problems: list[str] = []
    if len(reports) < 2:
        return problems
    items = list(reports.items())
    ref_name, ref = items[0]
    for name, rep in items[1:]:
        if rep.image_signature != ref.image_signature:
            shared = len(set(rep.image_ids) & set(ref.image_ids))
            problems.append(
                f"{name} and {ref_name} were evaluated on DIFFERENT images "
                f"({rep.image_signature} vs {ref.image_signature}; "
                f"{len(rep.image_ids)} and {len(ref.image_ids)} images, {shared} shared, "
                f"seeds {rep.seed} and {ref.seed}). The gap between their curves is partly the "
                "image draw and partly the noise draw, not the model."
            )
        if tuple(rep.severities) != tuple(ref.severities):
            problems.append(
                f"{name} ran severities {tuple(rep.severities)} but {ref_name} ran "
                f"{tuple(ref.severities)}; the summary bars average over different ladders."
            )
        if rep.class_support and ref.class_support and rep.class_support != ref.class_support:
            problems.append(
                f"{name} and {ref_name} have different per-class GT support on their subsets, so "
                "their APs are macro-averaged over different class sets."
            )
    return problems


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------


def plot_corruption_grid(
    img,
    corruptions: Iterable[str] = DEFAULT_CORRUPTIONS,
    severity: int = 3,
    boxes=None,
    labels=None,
    class_names: Sequence[str] | None = None,
    ncols: int = 5,
    seed: int = 0,
    image_id: int = 0,
    figsize_unit: float = 3.0,
):
    """The clean image plus every corruption at one severity.

    Show this before any robustness number. A reader has no way to judge
    "AP50 drops 40% at severity 3" without seeing what severity 3 looks like,
    and half of published corruption tables are calibrated to nothing. Passing
    `boxes` overlays the ground truth on every panel, which is the visual proof
    that these corruptions leave the labels valid.
    """
    names = list(corruptions)
    panels = [(None, 0)] + [(n, severity) for n in names]
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * figsize_unit, nrows * figsize_unit * 1.05))
    axes = np.atleast_1d(axes).ravel()
    base = _as_pil(img)

    for ax, (name, sev) in zip(axes, panels):
        if name is None:
            shown, title = base, "clean"
        else:
            rng = corruption_rng(seed, name, sev, image_id)
            shown = corrupt(base, name, sev, rng)
            title = CORRUPTIONS[name].caption(sev)
        draw_boxes(ax, shown, boxes, labels, class_names=class_names, title=title)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"photometric corruptions at severity {severity} -- no corruption moves, warps or "
                 "resizes a pixel, so the labels stay attached",
                 fontsize=11)
    fig.text(0.005, -0.01,
             "Caveat on the blur rows: gaussian_blur and motion_blur spread an object's visible "
             "support beyond its GT box (~+/-14 px at severity 5, quoted at a 640 px short side). "
             "On this GT that is ~5% of the median box's ~264 px short side, so the leak is mild "
             "and only the smallest few percent of boxes approach it. The label stays correct; its "
             "tightness degrades slightly.",
             fontsize=7, va="top", color="#C44E52")
    fig.tight_layout()
    return fig


def plot_severity_sweep(
    img,
    corruption: str,
    boxes=None,
    labels=None,
    class_names: Sequence[str] | None = None,
    seed: int = 0,
    image_id: int = 0,
    figsize_unit: float = 2.9,
):
    """One corruption, clean -> severity 5, to sanity-check the ladder is monotone."""
    sevs = [0, *SEVERITIES]
    fig, axes = plt.subplots(1, len(sevs), figsize=(len(sevs) * figsize_unit, figsize_unit * 1.15))
    for ax, s in zip(np.atleast_1d(axes).ravel(), sevs):
        rng = corruption_rng(seed, corruption, max(s, 1), image_id)
        draw_boxes(ax, corrupt(img, corruption, s, rng), boxes, labels,
                   class_names=class_names, title=CORRUPTIONS[corruption].caption(s))
    fig.suptitle(f"{corruption}: {CORRUPTIONS[corruption].why}", fontsize=10)
    fig.tight_layout()
    return fig


def plot_degradation_curves(
    reports: dict[str, RobustnessReport],
    key: str = "AP50",
    relative: bool = True,
    by: str = "corruption",
    ncols: int = 4,
):
    """Degradation curves, x = severity (0 = clean).

    by="corruption" : one panel per corruption, one line per model. Use this to
                      answer "which model survives glare".
    by="model"      : one panel per model, one line per corruption. Use this to
                      answer "what breaks this model first".

    `relative=True` plots retained fraction of the clean value, which is the
    comparable quantity; `relative=False` plots absolute AP50 and is the one you
    publish beside it, because a model can retain 90% of nothing.
    """
    if not reports:
        raise ValueError("no reports to plot")
    if by not in ("corruption", "model"):
        raise ValueError("by must be 'corruption' or 'model'")
    all_corruptions = sorted({c for r in reports.values() for c in r.corruptions})
    groups = all_corruptions if by == "corruption" else list(reports)

    # Nothing else in the pipeline asserts that these reports describe the same
    # images; drawing them on shared axes is precisely the moment it matters.
    comparability = check_reports_comparable(reports)
    for problem in comparability:
        warnings.warn(problem, stacklevel=2)

    # ONE colour per model (or per corruption under by="model") across the whole
    # figure, keyed off the unfiltered list. Indexing into the per-panel
    # filtered list gives the same model a different colour in each panel and a
    # third one in the summary bars.
    colour_keys = list(reports) if by == "corruption" else all_corruptions
    colour_of = {k: class_color(i) for i, k in enumerate(colour_keys)}
    dropped: list[str] = []

    npanels = len(groups) + 1  # + the summary panel
    ncols = min(ncols, npanels)
    nrows = math.ceil(npanels / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.4, nrows * 2.9), squeeze=False)
    axes = axes.ravel()

    # One shared y-limit across panels. Corruption plots are read by comparing
    # panel to panel; per-axes autoscaling would make a 5-point drop and a
    # 50-point drop look identical. Retention can exceed 1 (JPEG ringing
    # occasionally *adds* edge energy), so do not hard-cap at 1.05.
    # A report can carry a clean baseline and no corruption rows at all (an
    # aborted sweep, or `corruptions=()`). np.concatenate([]) raises, so fall
    # back to a unit axis rather than taking the whole figure down.
    curves = [rep.curve(c, key, relative=relative)[1]
              for rep in reports.values() for c in rep.corruptions]
    everything = np.concatenate(curves) if curves else np.zeros(1)
    ymax = max(float(_finite(everything).max()) * 1.08, 1.05 if relative else 1e-3)

    for k, g in enumerate(groups):
        ax = axes[k]
        if by == "corruption":
            series = [(m, r, g) for m, r in reports.items() if g in r.corruptions]
            missing = [m for m in reports if g not in reports[m].corruptions]
        else:
            series = [(c, reports[g], c) for c in reports[g].corruptions]
            missing = [c for c in all_corruptions if c not in reports[g].corruptions]
        for label, rep, corruption in series:
            xs, ys = rep.curve(corruption, key, relative=relative)
            ok = np.isfinite(ys)
            ax.plot(xs[ok], ys[ok], marker="o", ms=3.5, lw=1.5,
                    color=colour_of[label], label=label)
        if missing:
            # A silently absent line reads as "not measured differently",
            # which is not what it means.
            dropped.append(f"{g}: no data for {', '.join(missing)}")
            ax.text(0.02, 0.03, "missing: " + ", ".join(missing), transform=ax.transAxes,
                    fontsize=5.5, color="#C44E52", va="bottom")
        ax.set_title(g, fontsize=9)
        ax.set_xlabel("severity")
        ax.set_ylabel(f"retained {key}" if relative else key)
        ax.set_xticks([0, *SEVERITIES])
        ax.set_ylim(0, ymax)
        ax.grid(alpha=0.25)
        if relative:
            ax.axhline(1.0, color="k", lw=0.8, ls=":")
        if series:  # legend() on an empty axes only emits a UserWarning
            ax.legend(fontsize=6)

    # Summary panel in ABSOLUTE units, clean next to mean-corrupted, with mCR
    # only as the bar label. Two retention bars would say the same thing twice
    # and would hide that a model can retain 90% of a bad clean score.
    ax = axes[len(groups)]
    models = list(reports)
    x = np.arange(len(models))
    clean = np.array([reports[m].clean(key) for m in models])
    corrupted = np.array([reports[m].mean_corrupted(key) for m in models])
    mcr = np.array([reports[m].mcr(key) for m in models])
    b1 = ax.bar(x - 0.21, np.nan_to_num(clean), 0.42, color="#8C8C8C", label=f"clean {key}")
    b2 = ax.bar(x + 0.21, np.nan_to_num(corrupted), 0.42,
                color=[colour_of.get(m, class_color(i)) for i, m in enumerate(models)],
                label=f"mean corrupted {key}")
    ax.bar_label(b1, fmt="%.3f", fontsize=6)
    ax.bar_label(b2, labels=[f"{v:.3f}\nmCR {r * 100:.0f}%" for v, r in zip(corrupted, mcr)], fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7, rotation=15, ha="right")
    ax.set_ylim(0, max(float(_finite(np.concatenate([clean, corrupted])).max()) * 1.35, 1e-3))
    ax.set_title("absolute, not retention -- retention alone flatters a weak clean score", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6)

    for ax in axes[npanels:]:
        ax.axis("off")
    mode = "retained fraction of clean" if relative else "absolute"
    fig.suptitle(f"corruption degradation -- {key}, {mode}  "
                 f"(each model as trained by its own package)", fontsize=11)

    footnotes = list(comparability) + dropped
    unscored = sorted({c for r in reports.values() for c in r.unscored_classes})
    if unscored:
        footnotes.append(
            f"classes with no GT on the evaluated subset ({', '.join(unscored)}) are absent from "
            "every AP here; absolute values are not comparable to the headline table")
    if footnotes:
        fig.text(0.005, -0.01, "\n".join("! " + f for f in footnotes),
                 fontsize=6.5, va="top", color="#C44E52")
    fig.tight_layout()
    return fig


def comparison_rows(reports: dict[str, RobustnessReport], key: str = "AP50") -> list[dict]:
    """One record per model, for a generated README table.

    `image_set` is the point of the extra column: `n_images` matches even when
    two models were evaluated on disjoint draws, so a table without the
    signature cannot show that the rows are not comparable. Rows are also
    checked with `check_reports_comparable`, which warns.
    """
    for problem in check_reports_comparable(reports):
        warnings.warn(problem, stacklevel=2)
    return [
        {
            "model": m,
            f"clean_{key}": r.clean(key),
            f"mean_corrupted_{key}": r.mean_corrupted(key),
            "mCR": r.mcr(key),
            "worst_corruption": min(
                (c for c in r.corruptions if np.isfinite(r.mean_retention(c, key))),
                key=lambda c: r.mean_retention(c, key), default="",
            ),
            "n_images": len(r.image_ids),
            "image_set": r.image_signature,
            "seed": r.seed,
            "unscored_classes": ", ".join(r.unscored_classes),
            "train_augmentations": ", ".join(r.train_augmentations),
        }
        for m, r in reports.items()
    ]
