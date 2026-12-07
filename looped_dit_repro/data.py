"""Procedural text-to-image task: count / color / shape grounding.

GenEval-style automatic evaluation needs unambiguous prompts and images, so
the dataset is fully procedural: 1-2 groups of circles/squares in 4 colors,
placed on a 4x4 coarse grid (non-overlapping cells, small jitter), rendered
with 4x supersampling. Captions are built from a fixed template grammar and
tokenized with a tiny deterministic word-level vocabulary, e.g.
    "a picture of two red circles and three blue squares"

This replaces T5-XXL text embeddings + CC12M from the paper (disclosed
deviation); everything else (looping, deep supervision, SMA, flow matching)
is reproduced faithfully at mini scale.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from PIL import Image, ImageDraw

# ---------------------------------------------------------------- vocab

PAD_ID = 0
WORDS = [
    "a", "picture", "of",
    "one", "two", "three", "four", "five",
    "red", "blue", "green", "yellow",
    "circle", "circles", "square", "squares",
    "and",
]
WORD2ID = {w: i + 1 for i, w in enumerate(WORDS)}  # ids 1..17, 0 = pad
VOCAB_SIZE = 18
MAX_TEXT_LEN = 12  # longest template caption is 10 tokens

NUM_WORDS = ["one", "two", "three", "four", "five"]

# ---------------------------------------------------------------- palette

COLORS = ["red", "blue", "green", "yellow"]
COLOR_RGB = {
    "red": (214, 40, 40),
    "blue": (42, 120, 214),
    "green": (38, 160, 72),
    "yellow": (235, 193, 37),
}
BG_RGB = (242, 242, 242)
SHAPES = ["circle", "square"]

IMAGE_SIZE = 64
PATCH = 16
GRID_CELLS = 4  # coarse placement grid
CELL = IMAGE_SIZE // GRID_CELLS  # 16 px


# ---------------------------------------------------------------- specs


def make_spec(rng: np.random.Generator) -> dict:
    """Random scene spec: 1 or 2 groups, total shapes <= 5, distinct cells."""
    n_groups = 1 if rng.random() < 0.5 else 2
    if n_groups == 1:
        counts = [int(rng.integers(1, 6))]
    else:
        total = int(rng.integers(2, 6))
        c1 = int(rng.integers(1, total))
        counts = [c1, total - c1]

    groups = []
    for _ in range(n_groups):
        color = COLORS[int(rng.integers(0, len(COLORS)))]
        shape = SHAPES[int(rng.integers(0, len(SHAPES)))]
        groups.append((color, shape))
    if n_groups == 2 and groups[0] == groups[1]:
        # force the two groups to differ in color or shape
        c, s = groups[1]
        alts = [(cc, ss) for cc in COLORS for ss in SHAPES if (cc, ss) != groups[0]]
        groups[1] = alts[int(rng.integers(0, len(alts)))]

    total = sum(counts)
    cells = rng.permutation(GRID_CELLS * GRID_CELLS)[:total]
    placements = []
    for (color, shape), count in zip(groups, counts):
        for _ in range(count):
            cell = int(cells[len(placements)])
            cx, cy = cell % GRID_CELLS, cell // GRID_CELLS
            placements.append(
                dict(
                    color=color,
                    shape=shape,
                    cx=cx * CELL + CELL // 2,
                    cy=cy * CELL + CELL // 2,
                    r=float(rng.uniform(4.0, 5.0)),
                    jx=float(rng.uniform(-1.5, 1.5)),
                    jy=float(rng.uniform(-1.5, 1.5)),
                )
            )
    return dict(groups=[(c, s, n) for (c, s), n in zip(groups, counts)],
                placements=placements)


def render_spec(spec: dict, size: int = IMAGE_SIZE, ss: int = 4) -> Image.Image:
    """Render a spec with supersampled anti-aliased drawing.

    Downsample with BOX (pure area average): keeps coverage anti-aliasing on
    edges but, unlike LANCZOS, produces no ringing halo, so shape masks stay
    tight and the automatic evaluator's fill-ratio signal stays clean.
    """
    img = Image.new("RGB", (size * ss, size * ss), BG_RGB)
    d = ImageDraw.Draw(img)
    scale = size * ss // IMAGE_SIZE
    for p in spec["placements"]:
        cx = (p["cx"] + p["jx"]) * scale
        cy = (p["cy"] + p["jy"]) * scale
        r = p["r"] * scale
        bbox = [cx - r, cy - r, cx + r, cy + r]
        fill = COLOR_RGB[p["color"]]
        if p["shape"] == "circle":
            d.ellipse(bbox, fill=fill)
        else:
            d.rectangle(bbox, fill=fill)
    return img.resize((size, size), Image.BOX)


# ---------------------------------------------------------------- captions


def build_caption(spec: dict) -> str:
    parts = []
    for color, shape, count in spec["groups"]:
        word = NUM_WORDS[count - 1]
        shape_word = shape if count == 1 else shape + "s"
        parts.append(f"{word} {color} {shape_word}")
    return "a picture of " + " and ".join(parts)


def encode_caption(caption: str, max_len: int = MAX_TEXT_LEN):
    """Word-level encode, right-padded with PAD. Returns (ids, mask)."""
    ids = [WORD2ID[w] for w in caption.split()]
    assert len(ids) <= max_len, f"caption too long: {caption}"
    ids = ids + [PAD_ID] * (max_len - len(ids))
    mask = torch.tensor([i != PAD_ID for i in ids], dtype=torch.bool)
    return torch.tensor(ids, dtype=torch.long), mask


_CAPTION_RE = re.compile(
    r"(one|two|three|four|five) (red|blue|green|yellow) (circles?|squares?)"
)


def parse_caption(caption: str) -> dict:
    """caption -> {(color, shape): count}. Used as ground truth in eval."""
    out: dict = {}
    for num, color, shape in _CAPTION_RE.findall(caption):
        count = NUM_WORDS.index(num) + 1
        shape = shape[:-1] if shape.endswith("s") else shape
        out[(color, shape)] = out.get((color, shape), 0) + count
    return out


# ---------------------------------------------------------------- samples


def render_sample(seed: int):
    """Fully deterministic sample from an integer seed.

    Returns (x, ids, mask, caption, spec) with x float32 (3,64,64) in [-1,1].
    """
    rng = np.random.default_rng(seed)
    spec = make_spec(rng)
    img = render_spec(spec)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)
    x = torch.from_numpy(arr / 127.5 - 1.0)
    caption = build_caption(spec)
    ids, mask = encode_caption(caption)
    return x, ids, mask, caption, spec


def make_fixed_batch(n: int, seed: int, device="cpu"):
    """Fixed validation/probe batch: seeds seed..seed+n-1."""
    xs, ids, masks, captions, specs = [], [], [], [], []
    for i in range(n):
        x, tid, m, cap, spec = render_sample(seed + i)
        xs.append(x)
        ids.append(tid)
        masks.append(m)
        captions.append(cap)
        specs.append(spec)
    return dict(
        x=torch.stack(xs).to(device),
        ids=torch.stack(ids).to(device),
        mask=torch.stack(masks).to(device),
        captions=captions,
        specs=specs,
    )


def build_prompt_set(n: int = 128, seed: int = 777_001):
    """Deterministic eval prompt set (captions + token ids only)."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n:
        spec = make_spec(rng)
        cap = build_caption(spec)
        if cap in seen:
            continue
        seen.add(cap)
        ids, mask = encode_caption(cap)
        out.append(dict(caption=cap, ids=ids, mask=mask, gt=parse_caption(cap)))
    return out


def to_image_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1,1] tensor (3,H,W) -> uint8 (H,W,3)."""
    arr = x.permute(1, 2, 0).detach().float().cpu().numpy()
    return ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)