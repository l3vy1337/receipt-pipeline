from pathlib import Path

import pytest

from pipeline.classify import Classifier

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
CASES = [
    ("synthetic_receipt_hu.png", "receipt"),
    ("synthetic_invoice_hu.png", "invoice"),
    ("other_flower.jpg", "other"),
    ("other_china.jpg", "other"),
    ("cord_test_000.jpg", "receipt"),
]


@pytest.fixture(scope="module")
def clf():
    return Classifier()


@pytest.mark.parametrize("fname,expected", CASES)
def test_label(clf, fname, expected):
    path = SAMPLES / fname
    if not path.exists():
        pytest.skip(f"{fname} missing")
    r = clf.classify(path)
    assert r.label == expected, r.scores
    assert abs(sum(r.scores.values()) - 1) < 1e-3
    assert r.is_document == (expected != "other")
