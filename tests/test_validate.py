import datetime as dt

import pytest

from pipeline.common import load_config
from pipeline.extract import ExtractionResult
from pipeline.validate import errors, ocr_digits, validate, validate_and_correct

CFG = load_config()


def make_ocr(lines):
    out = []
    for text, conf in lines:
        words = [{"text": t, "box": [0, 0, 1, 1], "confidence": conf} for t in text.split(" | ")]
        out.append({"text": text, "words": words})
    return {"lines": out}


RECEIPT_OCR = make_ocr([
    ("KISBOLT KFT.", 0.9), ("TEJ | 778 Ft", 0.9), ("KENYÉR | 699 Ft", 0.9),
    ("ÖSSZESEN: | 1477 Ft", 0.95), ("ebből ÁFA 27%: | 314 Ft", 0.9), ("2026.11.28 17:42", 0.9),
])


def receipt(**kw):
    d = {"vendor": "KISBOLT KFT.", "date": "2026-11-28",
         "items": [{"name": "TEJ", "qty": 1, "unit_price": 778, "price": 778},
                   {"name": "KENYÉR", "qty": None, "unit_price": None, "price": 699}],
         "total": 1477, "vat": 314}
    d.update(kw)
    return d


def codes(issues, severity=None):
    return [i.code for i in issues if severity is None or i.severity == severity]


def test_valid_receipt():
    assert codes(validate(receipt(), RECEIPT_OCR, CFG)) == []


def test_sum_mismatch_and_duplicate_hint():
    items = receipt()["items"] + [{"name": "KENYÉR", "qty": None, "unit_price": None, "price": 699}]
    issues = validate(receipt(items=items), RECEIPT_OCR, CFG)
    err = errors(issues)
    assert codes(err) == ["sum_mismatch"]
    assert "probably not a real product" in err[0].message or "probably a duplicate" in err[0].message


def test_missing_item_hint():
    issues = validate(receipt(items=receipt()["items"][:1]), RECEIPT_OCR, CFG)
    msg = errors(issues)[0].message
    assert "The missing 699" in msg and "KENYÉR | 699 Ft" in msg


def test_net_items_plus_vat_is_ok():
    ocr = make_ocr([("A | 1000", 0.9), ("Nettó | 1000", 0.9), ("ÁFA 27% | 270", 0.9), ("Bruttó | 1270", 0.9),
                    ("2026.01.05", 0.9)])
    d = {"vendor": None, "date": "2026-01-05", "items": [{"name": "A", "qty": 1, "unit_price": 1000, "price": 1000}],
         "total": 1270, "vat": 270}
    assert codes(validate(d, ocr, CFG), "error") == []


def test_items_match_printed_subtotal():
    ocr = make_ocr([("A | 300,000", 0.9), ("Sub Total | 300,000", 0.9), ("Service | 15,000", 0.9),
                    ("Tax | 31,500", 0.9), ("TOTAL | 346,500", 0.9)])
    d = {"vendor": None, "date": None, "items": [{"name": "A", "qty": 1, "unit_price": None, "price": 300000}],
         "total": 346500, "vat": 31500}
    assert codes(validate(d, ocr, CFG), "error") == []


def test_line_mismatch_and_qty_line_item():
    items = [{"name": "TEJ", "qty": 2, "unit_price": 389, "price": 700},
             {"name": "1X @11000", "qty": None, "unit_price": None, "price": 777}]
    err = codes(validate(receipt(items=items), RECEIPT_OCR, CFG), "error")
    assert "line_mismatch" in err and "qty_line_item" in err


@pytest.mark.parametrize("vat,code,severity", [
    (1500, "vat_implausible", "error"),    # more than the total
    (600, "vat_implausible", "error"),     # 68% rate
    (200, "vat_mixed_rate", "warning"),    # 15.7%, between standard rates
])
def test_vat_checks(vat, code, severity):
    issues = validate(receipt(vat=vat), RECEIPT_OCR, CFG)
    assert any(i.code == code and i.severity == severity for i in issues)


@pytest.mark.parametrize("date,code,severity", [
    (None, "missing_date", "warning"),
    ("28/11/2026", "bad_date", "error"),
    ("2026-02-30", "bad_date", "error"),
    ("1999-12-31", "date_out_of_range", "error"),
    ((dt.date.today() + dt.timedelta(days=30)).isoformat(), "date_out_of_range", "error"),
    ("2026-11-27", "not_in_ocr", "error"),
])
def test_date_checks(date, code, severity):
    issues = validate(receipt(date=date), RECEIPT_OCR, CFG)
    assert any(i.code == code and i.severity == severity for i in issues), issues


def test_hallucinated_total_and_thousands_separator():
    assert "not_in_ocr" in codes(validate(receipt(total=1500), RECEIPT_OCR, CFG), "error")
    ocr = make_ocr([("A | 17.000", 0.9), ("TOTAL | 17.000", 0.9)])
    d = {"vendor": None, "date": None, "items": [{"name": "A", "qty": 1, "unit_price": None, "price": 17}],
         "total": 17, "vat": None}
    assert codes(validate(d, ocr, CFG), "error").count("thousands_separator") == 2


def test_low_ocr_confidence_flag():
    ocr = make_ocr([("TEJ | 778 Ft", 0.9), ("KENYÉR | 699 Ft", 0.2), ("ÖSSZESEN: | 1477 Ft", 0.9)])
    d = receipt(vendor=None, date=None, vat=None)
    flagged = [i.field for i in validate(d, ocr, CFG) if i.code == "low_ocr_confidence"]
    assert flagged == ["items[1].price"]


@pytest.mark.parametrize("line,date", [("Date | 23/2/2018 20.04:08", dt.date(2018, 2, 23)),
                                       ("Invoice | 25/03/18", dt.date(2018, 3, 25)),
                                       ("22 MAR 2018", dt.date(2018, 3, 22)),
                                       ("2026.11.28 17:42", dt.date(2026, 11, 28))])
def test_dates_in(line, date):
    from pipeline.validate import dates_in
    assert date in dates_in(line)


def test_numbers_in_dropped_decimal_point():
    from pipeline.validate import numbers_in
    assert 66.15 in numbers_in("Total | 66 15")
    assert numbers_in("12 450 Ft") == [12450]


def test_retry_that_deletes_a_value_is_not_used():
    ocr = make_ocr([("TEJ | 778 Ft", 0.9), ("ÖSSZESEN: | 778 Ft", 0.9)])
    first = receipt(items=receipt()["items"][:1], total=778, vat=None, vendor=None, date="2020-01-01")
    deleted = {**first, "date": None}
    r = validate_and_correct(first_try(first), ocr, "", "receipt", CFG, FakeExtractor(deleted))
    assert r.retried and r.used == "initial" and r.final["date"] == "2020-01-01"


def test_ocr_digits():
    assert ocr_digits("63 ooo") == "63 000"
    assert ocr_digits("Rp35. oo0") == "Rp35. 000"
    assert ocr_digits("KAKAOS CSIGA") == "KAKAOS CSIGA"


class FakeExtractor:
    def __init__(self, data):
        self.data = data
        self.errors_seen = None

    def retry(self, ocr_text, doc_type, previous, errs):
        self.errors_seen = errs
        return ExtractionResult(data=self.data, error=None, raw="", attempt=2)


def first_try(data):
    return ExtractionResult(data=data, error=None, raw="", attempt=1)


def test_retry_fixes():
    bad = receipt(items=receipt()["items"][:1])
    fake = FakeExtractor(receipt())
    r = validate_and_correct(first_try(bad), RECEIPT_OCR, "", "receipt", CFG, fake)
    assert not r.valid_initial and r.retried and r.fixed_by_retry and r.used == "retry"
    assert r.final == receipt() and any("add up to 778" in e for e in fake.errors_seen)


def test_retry_tie_keeps_first_answer():
    bad = receipt(items=receipt()["items"][:1])
    worse = receipt(items=receipt()["items"][:1], total=999)
    r = validate_and_correct(first_try(bad), RECEIPT_OCR, "", "receipt", CFG, FakeExtractor(worse))
    assert r.retried and r.fixed_by_retry is False and r.used == "initial" and r.final == bad


def test_valid_input_is_not_retried():
    fake = FakeExtractor(None)
    r = validate_and_correct(first_try(receipt()), RECEIPT_OCR, "", "receipt", CFG, fake)
    assert r.valid_initial and not r.retried and fake.errors_seen is None


def test_parse_failure_is_retried():
    failed = ExtractionResult(data=None, error="invalid JSON", raw="{", attempt=1)
    r = validate_and_correct(failed, RECEIPT_OCR, "", "receipt", CFG, FakeExtractor(receipt()))
    assert codes(r.issues_initial) == ["extraction_failed"] and r.fixed_by_retry
