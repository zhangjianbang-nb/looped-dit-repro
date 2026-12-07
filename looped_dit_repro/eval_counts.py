"""Automatic GenEval-style evaluation: count / color / shape grounding.

Given a generated image, segment connected components with a hysteresis
saturation mask (confident core grown into faint anti-aliased rims, so thin
chords are not lost), classify each component's color by nearest palette
entry and its shape by bounding-box geometry (a component counts as a square
only if its bbox is nearly fully filled AND its corner blocks are occupied;
otherwise it is a circle), then compare against the caption's ground truth.

Thresholds were calibrated on 500 ground-truth renders (~1600 shapes):
circles reach fill <= 0.88 / corner <= 0.73, squares stay at
fill >= 0.95 / corner >= 0.88, so both cutoffs below carry a margin.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .data import COLOR_RGB

SAT_CORE = 110  # saturation above this = definitely shape (segmentation seed)
SAT_RIM = 40  # saturation above this = maybe shape (growth target)
MIN_AREA_PX = 6  # ignore specks below this area
SQUARE_FILL_THRESH = 0.90  # bbox fill ratio: square ~1.0, circle ~pi/4
SQUARE_CORNER_THRESH = 0.80  # mean occupancy of the 4 bbox corner blocks

_PALETTE = np.array([COLOR_RGB[c] for c in COLOR_RGB], dtype=np.float32)
_PALETTE_NAMES = list(COLOR_RGB)


def _hysteresis_mask(sat: np.ndarray) -> np.ndarray:
    """Keep rim-level pixels only where connected to a core-level pixel."""
    rim = sat > SAT_RIM
    lab_rim, _ = ndimage.label(rim)
    core_labels = np.unique(lab_rim[sat > SAT_CORE])
    core_labels = core_labels[core_labels != 0]
    return np.isin(lab_rim, core_labels)


def _shape_of(sub: np.ndarray) -> tuple[str, float, float]:
    """Square vs circle from one component's tight boolean bbox."""
    h, w = sub.shape
    fill = float(sub.mean())
    k = max(1, min(3, h, w))
    corner = float(
        np.mean(
            [
                sub[:k, :k].mean(),
                sub[:k, -k:].mean(),
                sub[-k:, :k].mean(),
                sub[-k:, -k:].mean(),
            ]
        )
    )
    is_square = fill >= SQUARE_FILL_THRESH and corner >= SQUARE_CORNER_THRESH
    return ("square" if is_square else "circle"), fill, corner


def classify_image(arr: np.ndarray) -> list[dict]:
    """arr: (H, W, 3) uint8. Returns list of component dicts."""
    sat = arr.max(-1).astype(np.int32) - arr.min(-1).astype(np.int32)
    mask = _hysteresis_mask(sat)
    lab, n = ndimage.label(mask)  # 4-connectivity: diagonal touches stay split
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        area = len(ys)
        if area < MIN_AREA_PX:
            continue
        mean_rgb = arr[ys, xs].mean(0)
        dist = ((_PALETTE - mean_rgb) ** 2).sum(-1)
        color = _PALETTE_NAMES[int(dist.argmin())]
        sub = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        shape, fill, corner = _shape_of(sub)
        comps.append(
            dict(
                color=color,
                shape=shape,
                area=area,
                fill=round(fill, 3),
                corner=round(corner, 3),
            )
        )
    return comps


def counts_from_comps(comps: list[dict]) -> dict:
    out: dict = {}
    for c in comps:
        key = (c["color"], c["shape"])
        out[key] = out.get(key, 0) + 1
    return out


def score_counts(pred: dict, gt: dict) -> dict:
    """pred/gt: {(color, shape): count}. Strict = every group exact."""
    keys = set(pred) | set(gt)
    strict = all(pred.get(k, 0) == gt.get(k, 0) for k in keys)
    group_ok = [pred.get(k, 0) == v for k, v in gt.items()]
    total_match = sum(pred.values()) == sum(gt.values())
    return dict(
        strict=strict,
        group_acc=sum(group_ok) / max(len(group_ok), 1),
        total_match=total_match,
    )


def score_dataset(images: list[np.ndarray], prompts: list[dict]) -> dict:
    """images: list of (H,W,3) uint8; prompts: build_prompt_set() entries."""
    assert len(images) == len(prompts)
    per_prompt = []
    for img, p in zip(images, prompts):
        pred = counts_from_comps(classify_image(img))
        s = score_counts(pred, p["gt"])
        per_prompt.append(dict(caption=p["caption"], gt=p["gt"], pred=pred, **s))
    n = len(per_prompt)
    return dict(
        n=n,
        strict_acc=sum(s["strict"] for s in per_prompt) / n,
        group_acc=sum(s["group_acc"] for s in per_prompt) / n,
        total_match_acc=sum(s["total_match"] for s in per_prompt) / n,
        per_prompt=per_prompt,
    )