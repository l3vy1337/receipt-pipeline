from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError, field_validator

from .common import load_config, save_json
from .llm import LLMClient

SYSTEM_PROMPT = """You extract structured data from the OCR text of a {doc_type}.
The OCR text can contain recognition errors (O instead of 0, missing Hungarian accents, split or merged words).
" | " marks a wide horizontal gap between columns on the same line.

Return one JSON object with exactly these keys:
  vendor: name of the shop or the issuing company (the seller), string or null
  date: purchase / issue date as YYYY-MM-DD, or null
  items: purchased line items, each {{"name": string, "qty": number or null, "unit_price": number or null, "price": number or null}}
         price is the amount of the whole line (qty x unit_price), unit_price only if it is printed
  total: the final amount to pay including VAT (gross: "Bruttó", "Végösszeg", "Fizetendő", "TOTAL"), number or null
  vat: the total VAT / tax amount if it is printed, number or null

Rules:
- Numbers are plain JSON numbers without currency or thousands separators.
  Thousands can be separated by a comma, a dot or a space: "60,000" -> 60000, "12 450 Ft" -> 12450, "1 234,50" -> 1234.5.
- A line that ends with an amount is an item (or a total/tax line), never the vendor.
  The vendor is a shop or company name, usually at the top. If it is not readable, use null.
- Quantity detail lines like "2 db x 389 Ft", "db x 159 Ft", "3 x 1.50" or "1X @11000" belong to the neighbouring item:
  use them for its qty and unit_price, but never add them as separate items.
- On invoices with columns (quantity | unit price | amount), the last amount of the row is price, the one before it is unit_price.
- Subtotal, discount, tax, rounding and payment lines (cash, card, change) are not items.
- Use only what is in the text. Use null for missing values, never invent items or amounts.
- Fix obvious OCR errors in names (e.g. Hungarian accents), but keep amounts as printed.

Example OCR text:
PEKSEG BT
KIFLI | 135 Ft
3 db x 45 Ft
KAKAOS CSIGA | 2 | 290 | 580
OSSZESEN | 715
Example answer:
{{"vendor": "PÉKSÉG BT", "date": null, "items": [{{"name": "KIFLI", "qty": 3, "unit_price": 45, "price": 135}}, {{"name": "KAKAÓS CSIGA", "qty": 2, "unit_price": 290, "price": 580}}], "total": 715, "vat": null}}"""

RETRY_PROMPT = """Your answer failed these checks:
{errors}

Read the OCR text again and return the corrected JSON object.
Every amount must come from the OCR text: never change the total or a price just to make the numbers add up.
Do not delete a value (set it to null) because a check failed: correct it from the OCR text, or keep it.
If the document itself is inconsistent, keep the values that are printed on it."""

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "vendor": {"type": ["string", "null"]},
        "date": {"type": ["string", "null"]},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "qty": {"type": ["number", "null"]},
                    "unit_price": {"type": ["number", "null"]},
                    "price": {"type": ["number", "null"]},
                },
                "required": ["name", "qty", "unit_price", "price"],
            },
        },
        "total": {"type": ["number", "null"]},
        "vat": {"type": ["number", "null"]},
    },
    "required": ["vendor", "date", "items", "total", "vat"],
}


def parse_number(value) -> float | None:
    if value is None or isinstance(value, (int, float)):
        return value
    s = re.sub(r"[^\d,.\-]", "", str(value))
    if not re.search(r"\d", s):
        return None
    seps = [m.start() for m in re.finditer(r"[,.]", s)]
    if seps:
        last = seps[-1]
        decimals = len(s) - last - 1
        # "60,000" / "1.234" -> thousands, "1,5" / "12.50" -> decimal
        if decimals == 3 or len(seps) > 1 and s[last] == s[seps[-2]]:
            s = re.sub(r"[,.]", "", s)
        else:
            s = re.sub(r"[,.]", "", s[:last]) + "." + s[last + 1:]
    try:
        return float(s)
    except ValueError:
        return None


class Item(BaseModel):
    name: str
    qty: float | None = None
    unit_price: float | None = None
    price: float | None = None

    @field_validator("qty", "unit_price", "price", mode="before")
    @classmethod
    def _number(cls, v):
        return parse_number(v)


class Extraction(BaseModel):
    vendor: str | None = None
    date: str | None = None
    items: list[Item] = []
    total: float | None = None
    vat: float | None = None

    @field_validator("total", "vat", mode="before")
    @classmethod
    def _number(cls, v):
        return parse_number(v)


@dataclass
class ExtractionResult:
    data: dict | None
    error: str | None
    raw: str
    attempt: int
    llm: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def parse_response(text: str) -> tuple[dict | None, str | None]:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end < 0:
        return None, "no JSON object in the response"
    try:
        obj = json.loads(s[start:end + 1])
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    try:
        return Extraction.model_validate(obj).model_dump(), None
    except ValidationError as e:
        return None, f"schema error: {e.errors()[0]['loc']} {e.errors()[0]['msg']}"


class Extractor:
    def __init__(self, cfg: dict | None = None, client: LLMClient | None = None):
        self.cfg = cfg or load_config()
        self.client = client or LLMClient(self.cfg)

    def messages(self, ocr_text: str, doc_type: str) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT.format(doc_type=doc_type)},
            {"role": "user", "content": f"OCR text:\n{ocr_text}"},
        ]

    def _call(self, messages: list[dict], attempt: int) -> ExtractionResult:
        resp = self.client.chat(messages, schema=JSON_SCHEMA)
        data, error = parse_response(resp.text)
        return ExtractionResult(
            data=data,
            error=error,
            raw=resp.text,
            attempt=attempt,
            llm={"backend": resp.backend, "model": resp.model, "seconds": resp.seconds,
                 "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens},
            warnings=[f"extraction failed: {error}"] if error else [],
        )

    def extract(self, ocr_text: str, doc_type: str = "receipt") -> ExtractionResult:
        return self._call(self.messages(ocr_text, doc_type), attempt=1)

    def retry(self, ocr_text: str, doc_type: str, previous: ExtractionResult, errors: list[str]) -> ExtractionResult:
        msgs = self.messages(ocr_text, doc_type) + [
            {"role": "assistant", "content": previous.raw},
            {"role": "user", "content": RETRY_PROMPT.format(errors="\n".join(f"- {e}" for e in errors))},
        ]
        return self._call(msgs, attempt=previous.attempt + 1)


def load_stage_inputs(path: Path) -> tuple[str, str]:
    if path.is_dir():
        text = (path / "02_ocr.txt").read_text(encoding="utf-8")
        cls_file = path / "01_classify.json"
        doc_type = json.loads(cls_file.read_text())["label"] if cls_file.exists() else "receipt"
        return text, doc_type
    return path.read_text(encoding="utf-8"), "receipt"


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: LLM field extraction from OCR text")
    ap.add_argument("inputs", nargs="+", type=Path, help="outputs/<image> folders or .txt files")
    ap.add_argument("--doc-type", choices=["receipt", "invoice"])
    args = ap.parse_args()

    ex = Extractor()
    print(f"backend={ex.client.backend} model={ex.client.model}")
    for p in args.inputs:
        text, doc_type = load_stage_inputs(p)
        r = ex.extract(text, args.doc_type or doc_type)
        print(f"\n== {p.name} ({doc_type}, {r.llm['seconds']:.1f}s)")
        print(json.dumps(r.data, ensure_ascii=False, indent=2) if r.data else f"ERROR: {r.error}\n{r.raw}")
        if p.is_dir():
            save_json(r, p / "03_extract.json")


if __name__ == "__main__":
    main()
