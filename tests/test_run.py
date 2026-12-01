import json
from pathlib import Path

import pytest

from pipeline.run import Pipeline
from tests.test_extract import ollama_up

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture(scope="module")
def pipe():
    return Pipeline()


def test_non_document_stops_after_classifier(pipe, tmp_path):
    path = SAMPLES / "other_flower.jpg"
    if not path.exists():
        pytest.skip("run scripts/fetch_samples.py")
    r = pipe.process(path, tmp_path)
    assert r.status == "not_a_document" and r.ocr is None and r.extraction is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["00_input.jpg", "01_classify.json", "05_result.json"]


@pytest.mark.skipif(not ollama_up(), reason="ollama with qwen2.5:7b not running")
def test_synthetic_receipt_end_to_end(pipe, tmp_path):
    path = SAMPLES / "synthetic_receipt_hu.png"
    if not path.exists():
        pytest.skip("run scripts/fetch_samples.py")
    r = pipe.process(path, tmp_path)
    assert r.status in ("ok", "warnings"), r.warnings
    gt = json.loads((SAMPLES / "synthetic_receipt_hu.gt.json").read_text())
    assert r.final["total"] == gt["total"] and r.final["date"] == gt["date"]
    files = {p.name for p in tmp_path.iterdir()}
    assert {"01_classify.json", "02_ocr.json", "02_overlay.png", "03_extract.json", "04_validate.json", "05_result.json"} <= files
    summary = json.loads((tmp_path / "05_result.json").read_text())
    assert summary["status"] == r.status and summary["doc_type"] == "receipt"
