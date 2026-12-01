import json

import pytest
from PIL import Image

from eval.datasets import cord_fields, load_folder, sroie_date
from eval.evaluate import summarize_extraction
from eval.metrics import cer, cer_bag, field_scores, item_scores, norm_vendor


def test_cer():
    assert cer("TOTAL 60.000", "TOTAL 60.000") == 0
    assert cer("abcd", "abed") == 0.25
    assert cer("TOTAL | 60.000", "total 60.000") == 0


def test_cer_bag_ignores_order():
    a, b = "TOTAL 60.000\nTAX 5.455", "TAX 5.455\nTOTAL 60.000"
    assert cer_bag(a, b) == 0 and cer(a, b) > 0
    assert cer_bag("abc", "") == 1


def test_norm_vendor():
    assert norm_vendor("Papírgyár Kft.") == norm_vendor("PAPIRGYAR KFT")
    assert norm_vendor(None) == ""


def test_item_scores():
    gt = [{"price": 100}, {"price": 200}, {"price": 200}]
    assert item_scores(gt, gt)["exact"]
    s = item_scores([{"price": 100}, {"price": 200}, {"price": 999}], gt)
    assert not s["exact"] and s["precision"] == pytest.approx(2 / 3) and s["recall"] == pytest.approx(2 / 3)
    assert item_scores([], [])["f1"] == 1


def test_field_scores_only_labelled_fields():
    gt = {"vendor": "OJC MARKETING SDN BHD", "date": "2019-01-15", "total": 193.0}
    pred = {"vendor": "OJC Marketing Sdn. Bhd.", "date": "2019-01-15", "total": 193.0, "vat": 10, "items": []}
    s = field_scores(pred, gt)
    assert s["vendor"] and s["date"] and s["total"] and s["key_fields_correct"]
    assert "vat" not in s and "items" not in s
    s = field_scores({**pred, "total": 139.0}, gt)
    assert not s["total"] and s["key_fields_correct"] is False
    assert field_scores(None, gt)["key_fields_correct"] is False


def test_field_scores_vat_none_means_not_printed():
    assert field_scores({"vat": None}, {"vat": None})["vat"]
    assert not field_scores({"vat": 5}, {"vat": None})["vat"]


def test_cord_fields_with_sub_items():
    gt = {"menu": [{"nm": "JASMINE MT", "cnt": "1", "price": "24,000",
                    "sub": {"nm": "COCONUT JELLY", "price": "4,000"}},
                   {"nm": "FREE TOPPING", "cnt": "1X", "price": "0", "sub": [{"nm": "X", "price": "0"}]}],
          "sub_total": {"subtotal_price": "28,000", "tax_price": "2.545"},
          "total": {"total_price": "28,000"}}
    f = cord_fields(gt)
    assert [i["price"] for i in f["items"]] == [24000, 4000, 0]
    assert f["items"][2]["qty"] == 1
    assert f["total"] == 28000 and f["vat"] == 2545


@pytest.mark.parametrize("raw,iso", [("15/01/2019", "2019-01-15"), ("02-03-2018", "2018-03-02"),
                                     ("25 Dec 2017", "2017-12-25"), ("", None), ("garbage", None)])
def test_sroie_date(raw, iso):
    assert sroie_date(raw) == iso


def test_load_folder(tmp_path):
    Image.new("RGB", (10, 10)).save(tmp_path / "a.jpg")
    Image.new("RGB", (10, 10)).save(tmp_path / "b.png")
    (tmp_path / "a.json").write_text(json.dumps({"doc_type": "invoice", "total": 100, "note": "x"}))
    samples = {s.id: s for s in load_folder(tmp_path, "own", "receipt")}
    assert samples["own_a"].doc_type == "invoice" and samples["own_a"].gt == {"total": 100}
    assert samples["own_b"].doc_type == "receipt" and samples["own_b"].gt is None


def fake_row(i, source, first_ok, final_ok, valid, retried):
    gt = {"total": 100}
    return {
        "id": f"{source}_{i}", "source": source, "doc_type": "receipt", "cls_label": "receipt", "cls_conf": 0.9,
        "classified_as_doc": True, "ocr_conf": 0.8, "ocr_lines": 5, "ocr_s": 1.0, "cer": 0.1, "cer_bag": 0.2,
        "extract_s": 2.0, "parse_error": None, "valid_initial": valid, "retried": retried,
        "fixed_by_retry": (final_ok if retried else None), "valid_final": valid or final_ok,
        "used": "retry" if retried and final_ok else "initial", "errors_initial": [] if valid else ["sum_mismatch"],
        "errors_retry": [], "first": {}, "final": {}, "gt": gt,
        "score_first": {"total": first_ok, "key_fields_correct": first_ok},
        "score_final": {"total": final_ok, "key_fields_correct": final_ok},
        "score_e2e": {"total": final_ok, "key_fields_correct": final_ok}, "total_s": 3.0,
    }


def test_summarize_extraction(tmp_path):
    rows = [
        fake_row(0, "cord", True, True, True, False),     # correct, not flagged
        fake_row(1, "cord", False, True, False, True),    # wrong, caught, fixed
        fake_row(2, "cord", False, False, False, True),   # wrong, caught, not fixed
        fake_row(3, "cord", False, False, True, False),   # wrong, missed
        fake_row(4, "cord", True, True, False, True),     # false alarm
    ]
    report = summarize_extraction(rows, tmp_path)
    for heading in ("## 2. OCR", "## 3. Extraction", "## 4. Validation", "## 5. Self-correction retry", "## 6. End-to-end"):
        assert heading in report
    assert "66.7%" in report          # catch rate 2/3
    assert "50.0%" in report          # false alarms 1/2
    assert "1 / 2" in report          # wrong -> correct among the retried ones
    assert (tmp_path / "per_sample.csv").exists()
