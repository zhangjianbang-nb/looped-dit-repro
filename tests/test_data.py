"""Data + automatic-eval tests. The key test renders ground-truth images and
checks the GenEval-style classifier recovers the exact spec counts, which ties
the dataset and the evaluator together.

Runs under pytest or plain `python tests/test_data.py`.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from looped_dit_repro.data import (
    MAX_TEXT_LEN,
    PAD_ID,
    build_prompt_set,
    make_spec,
    parse_caption,
    render_sample,
    to_image_uint8,
)

try:
    from looped_dit_repro.eval_counts import (
        classify_image,
        counts_from_comps,
        score_counts,
        score_dataset,
    )

    HAS_EVAL = True
except ImportError:  # scipy missing
    HAS_EVAL = False

SKIPPED = []  # names of tests skipped this run (reported loudly in _main)


def test_render_determinism():
    a = render_sample(1234)
    b = render_sample(1234)
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert a[3] == b[3]
    c = render_sample(1235)
    assert not torch.equal(a[0], c[0])


def test_sample_ranges():
    x, ids, mask, caption, spec = render_sample(7)
    assert x.shape == (3, 64, 64) and x.dtype == torch.float32
    assert x.min() >= -1 and x.max() <= 1
    assert ids.shape == (MAX_TEXT_LEN,) and mask.shape == (MAX_TEXT_LEN,)
    assert ids.dtype == torch.long and mask.dtype == torch.bool
    total = sum(n for _, _, n in spec["groups"])
    assert 1 <= total <= 5
    assert len(spec["groups"]) in (1, 2)


def test_mask_is_ids_neq_pad():
    for seed in range(20):
        _, ids, mask, _, _ = render_sample(seed)
        assert torch.equal(mask, ids != PAD_ID)
        assert mask.sum() >= 3  # "a picture of ..." at least


def test_caption_roundtrip():
    for seed in range(30):
        _, _, _, caption, spec = render_sample(seed)
        gt = parse_caption(caption)
        expect = {(c, s): n for c, s, n in spec["groups"]}
        assert gt == expect, f"seed {seed}: {caption} -> {gt} != {expect}"


def test_spec_groups_differ():
    rng = np.random.default_rng(9)
    for _ in range(50):
        spec = make_spec(rng)
        if len(spec["groups"]) == 2:
            (c1, s1, _), (c2, s2, _) = spec["groups"]
            assert (c1, s1) != (c2, s2)


def test_prompt_set_unique():
    prompts = build_prompt_set(64, seed=777_001)
    assert len(prompts) == 64
    caps = [p["caption"] for p in prompts]
    assert len(set(caps)) == 64
    for p in prompts:
        assert p["gt"], f"empty gt for {p['caption']}"
        assert p["ids"].shape == (MAX_TEXT_LEN,)


def test_score_counts_logic():
    if not HAS_EVAL:
        SKIPPED.append("test_score_counts_logic")
        return
    gt = {("red", "circle"): 2, ("blue", "square"): 1}
    s = score_counts({("red", "circle"): 2, ("blue", "square"): 1}, gt)
    assert s["strict"] and s["group_acc"] == 1.0 and s["total_match"]
    s = score_counts({("red", "circle"): 3, ("blue", "square"): 1}, gt)
    assert not s["strict"] and abs(s["group_acc"] - 0.5) < 1e-9
    s = score_counts({("red", "circle"): 2}, gt)
    assert not s["strict"] and not s["total_match"]


def test_gt_images_classify_back():
    """KEY test: rendered ground truth must classify to the exact spec counts."""
    if not HAS_EVAL:
        SKIPPED.append("test_gt_images_classify_back")
        return
    n_ok = 0
    for seed in range(40):
        x, _, _, caption, _ = render_sample(seed)
        arr = to_image_uint8(x)
        gt = parse_caption(caption)
        pred = counts_from_comps(classify_image(arr))
        assert pred == gt, f"seed {seed}: {caption}\n  gt={gt}\n  pred={pred}"
        n_ok += 1
    assert n_ok == 40


def test_score_dataset_on_gt():
    if not HAS_EVAL:
        SKIPPED.append("test_score_dataset_on_gt")
        return
    images, prompts = [], []
    for seed in range(16):
        x, _, _, caption, _ = render_sample(seed)
        images.append(to_image_uint8(x))
        prompts.append(dict(caption=caption, gt=parse_caption(caption)))
    res = score_dataset(images, prompts)
    assert res["n"] == 16
    assert res["strict_acc"] == 1.0, res
    assert res["total_match_acc"] == 1.0
    assert res["group_acc"] == 1.0


def _main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    n_pass = 0
    for fn in fns:
        fn()
        if fn.__name__ in SKIPPED:
            print(f"SKIP {fn.__name__}")
        else:
            n_pass += 1
            print(f"PASS {fn.__name__}")
    if SKIPPED:
        print(f"WARNING: {len(SKIPPED)} test(s) SKIPPED (scipy unavailable): "
              + ", ".join(SKIPPED))
    print(f"{n_pass} passed, {len(SKIPPED)} skipped, {len(fns)} total")


if __name__ == "__main__":
    _main()