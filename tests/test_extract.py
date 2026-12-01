import json
import urllib.request

import pytest

from pipeline.common import load_config
from pipeline.extract import Extractor, parse_number, parse_response
from pipeline.llm import LLMResponse


@pytest.mark.parametrize("raw,expected", [
    ("60,000", 60000), ("60.000", 60000), ("12 450 Ft", 12450), ("1 234,50", 1234.5),
    ("12.50", 12.5), ("1,5", 1.5), ("60,000.00", 60000), ("1.234.567", 1234567),
    ("-60,000", -60000), (389, 389), (None, None), ("Ft", None),
])
def test_parse_number(raw, expected):
    assert parse_number(raw) == expected


def test_parse_response_fenced_and_string_numbers():
    text = '```json\n{"vendor": "X", "date": null, "items": [{"name": "A", "qty": "2", "unit_price": null, "price": "1 200"}], "total": "1.200", "vat": null}\n```'
    data, err = parse_response(text)
    assert err is None
    assert data["items"][0]["price"] == 1200
    assert data["total"] == 1200


@pytest.mark.parametrize("text", ["sorry, no idea", '{"vendor": "X", "items": [', '{"items": "nope"}'])
def test_parse_response_errors(text):
    data, err = parse_response(text)
    assert data is None and err


class FakeClient:
    backend, model = "fake", "fake"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def chat(self, messages, schema=None):
        self.calls.append(messages)
        return LLMResponse(text=self.answers.pop(0), model="fake", backend="fake", seconds=0.0)


def test_retry_sends_previous_answer_and_errors():
    first = '{"vendor": null, "date": null, "items": [], "total": 100, "vat": null}'
    second = '{"vendor": null, "date": null, "items": [{"name": "A", "qty": 1, "unit_price": 100, "price": 100}], "total": 100, "vat": null}'
    fake = FakeClient([first, second])
    ex = Extractor(cfg=load_config(), client=fake)
    r1 = ex.extract("A | 100\nTOTAL | 100")
    r2 = ex.retry("A | 100\nTOTAL | 100", "receipt", r1, ["items sum 0 != total 100"])
    assert r2.attempt == 2 and len(r2.data["items"]) == 1
    msgs = fake.calls[1]
    assert msgs[-2] == {"role": "assistant", "content": first}
    assert "items sum 0 != total 100" in msgs[-1]["content"]


def ollama_up() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
            return any(m["name"].startswith("qwen2.5:7b") for m in json.load(r)["models"])
    except OSError:
        return False


INVOICE_OCR = """SZÁMLA
Kelt: 2026.11.24 Teljesítés: 2026.11.24
Eladó: | Vevó:
Papírgyár Kft. | Minta Bt_
Megnevezés | Menny. Egységár | Nettó
Irodai papír A4 (500 lap) | 5 | 2 490 Ft | 12 450 Ft
Golyóstoll kék | 20 | 190 Ft | 3 800 Ft
Nettó összesen: | 16 250 Ft
ÁFA 27%: | 4 388 Ft
Bruttó végösszeg: | 20 638 Ft"""


@pytest.mark.skipif(not ollama_up(), reason="ollama with qwen2.5:7b not running")
def test_ollama_invoice():
    r = Extractor().extract(INVOICE_OCR, "invoice")
    assert r.error is None, r.raw
    d = r.data
    assert d["vendor"].startswith("Papírgyár")
    assert d["date"] == "2026-11-24"
    assert [i["price"] for i in d["items"]] == [12450, 3800]
    assert d["total"] == 20638 and d["vat"] == 4388
