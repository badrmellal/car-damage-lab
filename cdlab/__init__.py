"""cdlab -- shared plumbing for the car-damage detection lab.

Kept in a package rather than pasted into notebooks so that notebook 02 (DETR),
04 (YOLO26), 05 (SAM3) and 06 (DINOv3) provably use the same dataset parsing
and the same evaluation code. That is the only way the comparison means
anything.
"""

from . import coco, dataset, device, evaluate, viz  # noqa: F401

__all__ = ["coco", "dataset", "device", "evaluate", "viz"]
__version__ = "0.1.0"
