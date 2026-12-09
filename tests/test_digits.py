"""Scoreboard digit templates: segmentation, learning from confident OCR, re-reading frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from footvision.broadcast.digits import CropRead, DigitTemplates, segment
from footvision.broadcast.run import load_crops, relabel, save_crops
from footvision.config import BroadcastConfig

CFG = BroadcastConfig()
YELLOW, NAVY = (60, 175, 235), (60, 35, 20)  # BGR


def board(text: str, red_line: bool = False) -> np.ndarray:
    """A 78x40 number box: dark digits on yellow, with a dark bar on the right edge."""
    img = np.full((40, 78, 3), YELLOW, np.uint8)
    img[:, 72:] = NAVY
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 3)
    cv2.putText(img, text, ((72 - w) // 2, 32), cv2.FONT_HERSHEY_DUPLEX, 1.0, NAVY, 3)
    if red_line:
        cv2.line(img, (0, 20), (77, 20), (40, 40, 230), 1)
    return img


def read(text: str, ocr: str | None = None, conf: float = 0.95, red: bool = False) -> CropRead:
    return CropRead(segment(board(text, red), False, CFG), text if ocr is None else ocr, conf)


def templates() -> DigitTemplates:
    return DigitTemplates.fit([read(str(n)) for n in range(20)], CFG)


def test_segment_splits_digits_and_ignores_red_overlay() -> None:
    assert len(segment(board("7"), False, CFG)) == 1
    assert len(segment(board("12"), False, CFG)) == 2
    assert len(segment(board("12", red_line=True), False, CFG)) == 2
    assert segment(np.full((40, 78, 3), YELLOW, np.uint8), False, CFG) == []


def test_templates_read_numbers_the_ocr_got_wrong() -> None:
    t = templates()
    assert sum(t.counts()) == 10 + 2 * 10  # 0-9 one digit each, 10-19 two each
    assert t.number(read("17", ocr="1").digits) == 17
    assert t.number(read("6", ocr="").digits) == 6
    assert t.number([]) is None


def test_low_confidence_and_length_mismatch_do_not_teach() -> None:
    reads = [read("7", ocr="1", conf=0.4), read("8", ocr="88")]
    assert sum(DigitTemplates.fit(reads, CFG).counts()) == 0


def test_unlike_shape_is_unreadable() -> None:
    blob = np.zeros((24, 16), np.uint8)
    blob[:, :3] = 255
    blob[:3, :] = 255
    assert templates().number([blob]) is None


def test_relabel_replaces_ocr_values(tmp_path: Path) -> None:
    crops = [read(str(n)) for n in range(20)] + [read("7", ocr="1", conf=0.95)]
    # frame rows: t, visible, pa, pb, sa, sb, wipe, crop ids
    timeline = {"frames": [[0.0, True, 1, 3, None, None, 0.0, 20, 3, -1, -1],
                           [0.2, False, None, None, None, None, 0.0, -1, -1, -1, -1]]}  # fmt: skip
    save_crops(tmp_path / "c.npz", crops)
    loaded = load_crops(tmp_path / "c.npz")
    assert [c.text for c in loaded] == [c.text for c in crops]
    new, info = relabel(timeline, loaded, CFG)
    assert info["digit_reader"] == "templates"
    assert new["frames"][0][2:4] == [7, 3]
    assert new["frames"][1] == timeline["frames"][1]


def test_relabel_without_templates_keeps_ocr() -> None:
    timeline = {"frames": [[0.0, True, 1, 3, None, None, 0.0, 0, 0, -1, -1]]}
    new, info = relabel(timeline, [CropRead([], "", 0.0)], CFG)
    assert new is timeline and info == {"digit_reader": "ocr"}
