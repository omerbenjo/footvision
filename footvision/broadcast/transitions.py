"""Replay transitions ("wipes"): the graphic a broadcast shows before and after a replay.

A wipe is drawn in a few flat colours (a logo on a plain disc, a coloured band). Its colours
are learnt from a few example frames (`wipe_examples_s` in the broadcast file); a frame is a
wipe frame when enough of its flat pixels have those colours. Animated wipes still match,
because every phase is drawn in the same colours.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from footvision.config import Box, BroadcastConfig

Image = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]


def thumb_mask(
    shape: tuple[int, int], masks: Sequence[Box], frame_size: tuple[int, int]
) -> BoolArray:
    """True where the thumbnail is not covered by an overlay box (boxes in full-frame px)."""
    h, w = shape
    sx, sy = w / frame_size[0], h / frame_size[1]
    keep = np.ones((h, w), bool)
    for x1, y1, x2, y2 in masks:
        keep[int(y1 * sy) : int(np.ceil(y2 * sy)), int(x1 * sx) : int(np.ceil(x2 * sx))] = False
    return keep


def flat_pixels(thumb: Image, keep: BoolArray, max_std: float) -> BoolArray:
    g = cv2.cvtColor(np.ascontiguousarray(thumb), cv2.COLOR_BGR2GRAY).astype(np.float32)
    var = cv2.blur(g * g, (5, 5)) - cv2.blur(g, (5, 5)) ** 2
    return np.asarray((np.sqrt(np.maximum(var, 0)) < max_std) & keep, dtype=bool)


def wipe_colours(
    examples: Sequence[Image], keep: BoolArray, cfg: BroadcastConfig
) -> NDArray[np.float32]:
    """Dominant flat colours (BGR) of the example wipe frames."""
    pix = [t[flat_pixels(t, keep, cfg.wipe_flat_std)].reshape(-1, 3) for t in examples]
    data = np.concatenate(pix).astype(np.float32)
    k = min(cfg.wipe_colours, len(data))
    if k == 0:
        raise ValueError("the wipe examples have no flat pixels; pick frames showing the wipe")
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(data, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(labels.ravel(), minlength=k) / len(labels)
    return np.asarray(centres[share >= cfg.wipe_min_colour_share], dtype=np.float32)


def wipe_fraction(
    thumb: Image, colours: NDArray[np.float32], keep: BoolArray, cfg: BroadcastConfig
) -> float:
    """Share of the unmasked thumbnail that is flat and in a wipe colour."""
    flat = flat_pixels(thumb, keep, cfg.wipe_flat_std)
    dist = np.linalg.norm(thumb.astype(np.float32)[:, :, None, :] - colours[None, None], axis=-1)
    hit = (dist.min(axis=-1) < cfg.wipe_colour_tol) & flat
    return float(hit.sum()) / max(int(keep.sum()), 1)


@dataclass(frozen=True)
class Wipe:
    start: float
    end: float


def wipe_episodes(
    times: Sequence[float], fractions: Sequence[float], cfg: BroadcastConfig
) -> list[Wipe]:
    """Runs of wipe frames; runs separated by up to `wipe_gap_frames` frames are merged."""
    out: list[Wipe] = []
    last_i = -(10**9)
    for i, (t, f) in enumerate(zip(times, fractions, strict=True)):
        if f < cfg.wipe_min_frac:
            continue
        if out and i - last_i <= cfg.wipe_gap_frames + 1:
            out[-1] = Wipe(out[-1].start, t)
        else:
            out.append(Wipe(t, t))
        last_i = i
    return out
