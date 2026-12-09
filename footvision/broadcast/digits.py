"""Scoreboard digits by template, learnt per broadcast from the OCR's confident reads (ADR-0034).

The OCR model misread this font's 0, 6, 7 and 8 often enough to break the score chain
(about 4% of frames wrong, against under 0.3% here). A scoreboard uses one font, so each
number is split into digit shapes and each shape is matched against shapes the OCR read
with high confidence elsewhere in the same broadcast (k nearest, by correlation). A shape
that matches nothing well is unreadable, never guessed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from footvision.config import BroadcastConfig

Image = NDArray[np.uint8]
DIGIT_SIZE = (16, 24)  # width, height of a normalised digit shape
SCALE = 3  # crops are upscaled before thresholding


def digit_mask(crop: Image, light_on_dark: bool, cfg: BroadcastConfig) -> Image:
    """Digit pixels (255) of a number crop. Red overlay pixels (a video player's progress bar
    drawn over the board) are filled in from their neighbours first."""
    bgr = np.ascontiguousarray(crop)
    b, g, r = (bgr[:, :, i].astype(np.int32) for i in range(3))
    red = (r > cfg.overlay_red_min) & (r - g > cfg.overlay_red_margin)
    red &= r - b > cfg.overlay_red_margin
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if light_on_dark:
        grey = 255 - grey
    if red.any():
        grey = cv2.inpaint(grey, red.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    big = cv2.resize(grey, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    _, mask = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return np.asarray(mask, np.uint8)


def segment(crop: Image, light_on_dark: bool, cfg: BroadcastConfig) -> list[Image]:
    """Digit shapes left to right, each DIGIT_SIZE, values 0-255. Blobs that touch the left or
    right edge (box borders), or are too short, too tall or too wide for a digit, are skipped."""
    mask = digit_mask(crop, light_on_dark, cfg)
    h_img, w_img = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found: list[tuple[int, Image]] = []
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        if not cfg.digit_min_height * h_img <= h <= cfg.digit_max_height * h_img:
            continue
        if x == 0 or x + w >= w_img or w > cfg.digit_max_width * w_img:
            continue
        shape = (labels[y : y + h, x : x + w] == i).astype(np.float32)
        small = cv2.resize(shape, DIGIT_SIZE, interpolation=cv2.INTER_AREA)
        found.append((x, np.asarray(np.round(small * 255), np.uint8)))
    return [d for _, d in sorted(found, key=lambda f: f[0])]


def _unit(shapes: NDArray[np.float64]) -> NDArray[np.float64]:
    centred = shapes - shapes.mean(axis=1, keepdims=True)
    return np.asarray(centred / (np.linalg.norm(centred, axis=1, keepdims=True) + 1e-6))


@dataclass(frozen=True)
class CropRead:
    """One number crop as read in the first pass: its digit shapes and the OCR's answer."""

    digits: list[Image]
    text: str
    conf: float


class DigitTemplates:
    """Digit shapes with labels, from crops the OCR read confidently with matching length."""

    def __init__(
        self, shapes: NDArray[np.float64], labels: NDArray[np.int64], cfg: BroadcastConfig
    ):
        self.shapes = _unit(shapes.reshape(len(shapes), -1)) if len(shapes) else shapes
        self.labels, self.cfg = labels, cfg

    @classmethod
    def fit(cls, reads: Sequence[CropRead], cfg: BroadcastConfig) -> DigitTemplates:
        shapes: list[Image] = []
        labels: list[int] = []
        for r in reads:
            text = r.text.strip()
            if r.conf >= cfg.digit_boot_conf and text.isdigit() and len(text) == len(r.digits):
                shapes += r.digits
                labels += [int(c) for c in text]
        size = DIGIT_SIZE[0] * DIGIT_SIZE[1]
        arr = np.asarray(shapes, np.float64).reshape(len(shapes), size)
        return cls(arr, np.asarray(labels, np.int64), cfg)

    def counts(self) -> list[int]:
        return [int(c) for c in np.bincount(self.labels, minlength=10)]

    def number(self, digits: Sequence[Image]) -> int | None:
        """The number shown, or None when there are no templates, no digit, more than two,
        or a shape whose best match is below `digit_min_corr`."""
        if not len(self.labels) or not 1 <= len(digits) <= 2:
            return None
        text = ""
        for d in digits:
            v = _unit(np.asarray(d, np.float64).reshape(1, -1))[0]
            corr = self.shapes @ v
            near = np.argsort(-corr)[: self.cfg.digit_k]
            if corr[near[0]] < self.cfg.digit_min_corr:
                return None
            votes = np.bincount(self.labels[near], weights=corr[near], minlength=10)
            text += str(int(votes.argmax()))
        return int(text)
