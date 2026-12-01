from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pipeline.ocr import OCR, OCRWord, estimate_skew, group_lines, rotate

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def text_page() -> np.ndarray:
    img = Image.new("L", (600, 800), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 22)
    for i in range(20):
        d.text((40, 40 + 36 * i), f"LINE {i:02d} ITEM NAME      {i * 100:>6} Ft", font=font, fill=0)
    return np.array(img)


@pytest.mark.parametrize("angle", [-6.0, -2.5, 0.0, 4.0])
def test_estimate_skew(angle):
    rotated = rotate(text_page(), -angle)
    assert estimate_skew(rotated) == pytest.approx(angle, abs=0.3)


def test_group_lines():
    words = [
        OCRWord("778 Ft", [300, 102, 380, 122], 0.9),
        OCRWord("TEJ", [20, 100, 60, 120], 0.8),
        OCRWord("ALMA", [20, 140, 80, 160], 0.4),
    ]
    lines = group_lines(words)
    assert [l.text for l in lines] == ["TEJ | 778 Ft", "ALMA"]
    assert lines[0].box == [20, 100, 380, 122]
    assert lines[0].min_confidence == 0.8


@pytest.fixture(scope="module")
def ocr():
    return OCR()


def test_synthetic_receipt(ocr):
    path = SAMPLES / "synthetic_receipt_hu.png"
    if not path.exists():
        pytest.skip("run scripts/fetch_samples.py")
    r, gray = ocr.run(path)
    assert r.deskew_angle == pytest.approx(-3.0, abs=0.5)
    assert r.mean_confidence > 0.7
    for token in ["NYUGTA", "2503", "778", "Budapest"]:
        assert token in r.text
    assert gray.ndim == 2
