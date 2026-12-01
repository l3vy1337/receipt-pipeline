from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path

from rapidfuzz import fuzz

from .common import load_config, save_json
from .extract import ExtractionResult, Extractor, parse_number

NUMBER_RE = re.compile(r"\d[\d ,.]*\d|\d")
QTY_LINE_RE = re.compile(r"^\s*([\dIl|]+\s*[xX×]\b|[\dIl|]+\s*db\b|db\s*[xX×]|[xX×]\s*\d)", re.IGNORECASE)


@dataclass
class Issue:
    code: str
    field: str
    message: str
    severity: str  # error -> triggers a retry, warning -> only flagged


@dataclass
class ValidationReport:
    valid_initial: bool
    issues_initial: list[Issue]
    retried: bool
    valid_final: bool
    issues_final: list[Issue]
    fixed_by_retry: bool | None
    used: str
    final: dict | None
    retry: ExtractionResult | None = None
    issues_retry: list[Issue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def ocr_words(ocr) -> list[dict]:
    d = asdict(ocr) if is_dataclass(ocr) else ocr
    return [{**w, "line": line["text"]} for line in d["lines"] for w in line["words"]]


def ocr_digits(s: str) -> str:
    # "63 ooo" -> "63 000"
    while True:
        t = re.sub(r"(?<=\d)[oO]|(?<=\d[ ,.])[oO]|(?<=\d[,.] )[oO]|[oO](?=\d)", "0", s)
        if t == s:
            return s
        s = t


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUMBER_RE.finditer(ocr_digits(text)):
        if (n := parse_number(m.group())) is not None:
            out.append(n)
        # OCR often drops the decimal point: "66 15" -> 66.15
        if d := re.fullmatch(r"(\d+) (\d{2})", m.group()):
            out.append(float(f"{d[1]}.{d[2]}"))
    return out


def find_number(value: float, words: list[dict]) -> dict | None:
    best = None
    for w in words:
        if any(abs(n - value) < 0.005 for n in numbers_in(w["text"])):
            if best is None or w["confidence"] > best["confidence"]:
                best = w
    if best is None:
        # amount split into several OCR words: "Rp38" "000"
        for line in dict.fromkeys(w["line"] for w in words):
            if any(abs(n - value) < 0.005 for n in numbers_in(line)):
                ws = [w for w in words if w["line"] == line]
                return {**min(ws, key=lambda w: w["confidence"]), "text": line}
    return best


DATE_RE = re.compile(r"\d{1,4}\s?[./\-]\s?\d{1,2}\s?[./\-]\s?\d{2,4}|\d{1,2}\s?[A-Za-z]{3,9}\.?\s?\d{2,4}")


def dates_in(text: str) -> set[dt.date]:
    from dateutil import parser as dateparser

    out = set()
    for m in DATE_RE.finditer(text):
        for dayfirst in (True, False):
            try:
                out.add(dateparser.parse(m.group().replace(" ", ""), dayfirst=dayfirst).date())
            except (ValueError, OverflowError):
                pass
    return out


def find_date(value: dt.date, words: list[dict]) -> dict | None:
    y, m, d = value.year, value.month, value.day
    compact = {f"{y}{m:02}{d:02}", f"{d:02}{m:02}{y}", f"{m:02}{d:02}{y}", f"{d:02}{m:02}{y % 100:02}",
               f"{y % 100:02}{m:02}{d:02}", f"{m:02}{d:02}{y % 100:02}"}
    lines: dict[str, list[dict]] = {}
    for w in words:
        lines.setdefault(w["line"], []).append(w)
    for line, ws in lines.items():
        if value in dates_in(line) or any(p in re.sub(r"\D", "", line) for p in compact):
            return min(ws, key=lambda w: w["confidence"])
    return None


SUBTOTAL_RE = re.compile(r"sub\s*-?\s*tota|r[eé]sz\s*[oö]sszeg|[oö]sszesen|nett[oó]", re.IGNORECASE)


def subtotals(words: list[dict]) -> list[float]:
    out = []
    for line in {w["line"] for w in words if SUBTOTAL_RE.search(w["line"])}:
        out += [n for m in NUMBER_RE.finditer(line) if (n := parse_number(m.group())) is not None]
    return out


def check_amounts(data: dict, cfg: dict, subtotal_values: list[float] = ()) -> list[Issue]:
    issues = []
    items, total, vat = data.get("items") or [], data.get("total"), data.get("vat")
    tol = lambda ref: max(cfg["sum_tolerance_abs"], cfg["sum_tolerance_rel"] * abs(ref or 0))

    if total is None:
        issues.append(Issue("missing_total", "total", "the total amount is missing", "error"))
    if not items:
        issues.append(Issue("no_items", "items", "no items were extracted", "error"))

    for i, it in enumerate(items):
        q, u, p = it.get("qty"), it.get("unit_price"), it.get("price")
        if QTY_LINE_RE.match(it["name"]):
            issues.append(Issue("qty_line_item", f"items[{i}]",
                                f"item '{it['name']}' looks like a quantity line (e.g. '2 x', '1X @', '3 db'), not a product: "
                                "merge it into the neighbouring item's qty instead of listing it", "error"))
        if p is None:
            issues.append(Issue("missing_price", f"items[{i}].price", f"item '{it['name']}' has no price", "warning"))
        elif q is not None and u is not None and abs(q * u - p) > tol(p):
            issues.append(Issue("line_mismatch", f"items[{i}]",
                                f"item '{it['name']}': qty {q:g} x unit_price {u:g} = {q * u:g}, but price is {p:g}", "error"))

    if total is not None and items:
        s = sum(it.get("price") or 0 for it in items)
        gross_ok = abs(s - total) <= tol(total)
        net_ok = vat is not None and abs(s + vat - total) <= tol(total)
        subtotal_ok = any(abs(s - st) <= tol(st) for st in subtotal_values)
        if not (gross_ok or net_ok or subtotal_ok):
            issues.append(Issue("sum_mismatch", "items",
                                f"the item prices add up to {s:g}, but the total is {total:g} (difference {total - s:g}). "
                                "Check for duplicated or missing items, quantity lines added as items, "
                                "and subtotal/tax/payment lines added as items", "error"))

    if vat is not None and total is not None:
        if vat < 0 or vat >= total:
            issues.append(Issue("vat_implausible", "vat", f"VAT {vat:g} is not between 0 and the total {total:g}", "error"))
        elif vat > 0:
            rate = vat / (total - vat)
            rates = cfg["vat_rates"]
            if not any(abs(rate - r) <= 0.01 for r in rates):
                if min(rates) <= rate <= max(rates):
                    issues.append(Issue("vat_mixed_rate", "vat", f"implied VAT rate {rate:.1%} is not a standard rate (mixed rates?)", "warning"))
                else:
                    issues.append(Issue("vat_implausible", "vat",
                                        f"VAT {vat:g} means a rate of {rate:.1%} on {total - vat:g}, which is not a plausible VAT rate", "error"))
    return issues


def check_date(data: dict) -> tuple[list[Issue], dt.date | None]:
    raw = data.get("date")
    if not raw:
        return [Issue("missing_date", "date", "no date was extracted", "warning")], None
    try:
        d = dt.date.fromisoformat(raw)
    except ValueError:
        return [Issue("bad_date", "date", f"date '{raw}' is not a valid YYYY-MM-DD date", "error")], None
    if not dt.date(2000, 1, 1) <= d <= dt.date.today() + dt.timedelta(days=1):
        return [Issue("date_out_of_range", "date", f"date {raw} is not between 2000-01-01 and today", "error")], d
    return [], d


def check_ocr_support(data: dict, date: dt.date | None, words: list[dict], thr: float) -> list[Issue]:
    issues = []

    def flag(field_name: str, shown: str, w: dict | None, value: float | None = None):
        if w is None and value is not None and (big := find_number(value * 1000, words)):
            issues.append(Issue("thousands_separator", field_name,
                                f"{field_name}={shown} is wrong: the OCR text has '{big['text']}', which is {value * 1000:g}. "
                                "In this document '.' or ',' before three digits is a thousands separator", "error"))
        elif w is None:
            severity = "error" if field_name in ("total", "date") else "warning"
            issues.append(Issue("not_in_ocr", field_name, f"{field_name}={shown} was not found in the OCR text", severity))
        elif w["confidence"] < thr:
            issues.append(Issue("low_ocr_confidence", field_name,
                                f"{field_name}={shown} comes from OCR text '{w['text']}' with confidence {w['confidence']:.2f}", "warning"))

    for name in ("total", "vat"):
        if data.get(name) is not None:
            flag(name, f"{data[name]:g}", find_number(data[name], words), data[name])
    for i, it in enumerate(data.get("items") or []):
        if it.get("price") is not None:
            flag(f"items[{i}].price", f"{it['price']:g}", find_number(it["price"], words), it["price"])
    if date is not None:
        flag("date", data["date"], find_date(date, words))
    if data.get("vendor"):
        best = max(words, key=lambda w: fuzz.partial_ratio(data["vendor"].lower(), w["line"].lower()), default=None)
        if best is None or fuzz.partial_ratio(data["vendor"].lower(), best["line"].lower()) < 70:
            best = None
        flag("vendor", repr(data["vendor"]), best)
    return issues


def unused_amounts(data: dict, words: list[dict], limit: int = 6) -> list[str]:
    used = [data.get("total"), data.get("vat")]
    for it in data.get("items") or []:
        used += [it.get("price"), it.get("unit_price"), it.get("qty")]
    used = [u for u in used if u is not None]
    lines = []
    for w in words:
        for m in NUMBER_RE.finditer(w["text"]):
            n = parse_number(m.group())
            if n is not None and n >= 10 and not any(abs(n - u) < 0.005 for u in used) and w["line"] not in lines:
                lines.append(w["line"])
    return lines[:limit]


def validate(data: dict | None, ocr, cfg: dict, parse_error: str | None = None) -> list[Issue]:
    if data is None:
        return [Issue("extraction_failed", "*", parse_error or "no data", "error")]
    words = ocr_words(ocr)
    issues = check_amounts(data, cfg["validate"], subtotals(words))
    date_issues, date = check_date(data)
    issues += date_issues
    issues += check_ocr_support(data, date, words, cfg["ocr"]["low_conf_threshold"])
    for i in issues:
        if i.code in ("sum_mismatch", "no_items"):
            i.message += "".join(f". {h}" for h in sum_hints(data, words))
    return issues


def sum_hints(data: dict, words: list[dict]) -> list[str]:
    hints = []
    items, total = data.get("items") or [], data.get("total")
    unused = unused_amounts(data, words)
    if total is not None and items:
        diff = total - sum(it.get("price") or 0 for it in items)
        same = [it["name"] for it in items if it.get("price") is not None and abs(it["price"] + diff) < 0.005]
        if len(same) == 1:
            hints.append(f"The extra {-diff:g} equals the price of item '{same[0]}': it is probably a duplicate "
                         "or a quantity line, remove it")
        elif same:
            hints.append(f"The extra {-diff:g} equals the price of each of these items: "
                         + ", ".join(f"'{n}'" for n in same) + ". One of them is probably not a real product, remove it")
        for line in unused:
            if any(abs((parse_number(m.group()) or -1) - diff) < 0.005 for m in NUMBER_RE.finditer(line)):
                hints.append(f"The missing {diff:g} is on the OCR line '{line}': it is probably an item you left out")
    if unused:
        hints.append("OCR lines with amounts you did not use: " + "; ".join(f"'{l}'" for l in unused))
    return hints


def errors(issues: list[Issue]) -> list[Issue]:
    return [i for i in issues if i.severity == "error"]


def validate_and_correct(extraction: ExtractionResult, ocr, ocr_text: str, doc_type: str, cfg: dict,
                         extractor: Extractor | None = None, retry: bool = True) -> ValidationReport:
    first = validate(extraction.data, ocr, cfg, extraction.error)
    first_err = errors(first)
    report = ValidationReport(
        valid_initial=not first_err, issues_initial=first, retried=False,
        valid_final=not first_err, issues_final=first, fixed_by_retry=None,
        used="initial", final=extraction.data,
    )
    if not first_err or not retry or cfg["validate"].get("max_retries", 1) < 1:
        report.warnings = [i.message for i in first_err]
        return report

    extractor = extractor or Extractor(cfg)
    second_ex = extractor.retry(ocr_text, doc_type, extraction, [i.message for i in first_err])
    second = validate(second_ex.data, ocr, cfg, second_ex.error)
    second_err = errors(second)
    report.retried = True
    report.retry = second_ex
    report.issues_retry = second
    report.fixed_by_retry = not second_err
    # deleting a value must not count as fixing it
    dropped = [k for k in ("vendor", "date", "total")
               if (extraction.data or {}).get(k) is not None and (second_ex.data or {}).get(k) is None]
    if len(second_err) + len(dropped) < len(first_err) and second_ex.data is not None:
        report.used, report.final, report.issues_final, report.valid_final = "retry", second_ex.data, second, not second_err
    report.warnings = [i.message for i in errors(report.issues_final)]
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4: rule-based validation with one LLM self-correction retry")
    ap.add_argument("folders", nargs="+", type=Path, help="outputs/<image> folders with 02_ocr.json and 03_extract.json")
    ap.add_argument("--no-retry", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    extractor = None if args.no_retry else Extractor(cfg)
    for folder in args.folders:
        ocr = json.loads((folder / "02_ocr.json").read_text(encoding="utf-8"))
        ex = ExtractionResult(**json.loads((folder / "03_extract.json").read_text(encoding="utf-8")))
        cls_file = folder / "01_classify.json"
        doc_type = json.loads(cls_file.read_text())["label"] if cls_file.exists() else "receipt"

        r = validate_and_correct(ex, ocr, ocr["text"], doc_type, cfg, extractor, retry=not args.no_retry)
        status = "OK" if r.valid_initial else ("FIXED by retry" if r.fixed_by_retry else
                                               "retry did not fix" if r.retried else "INVALID")
        print(f"\n== {folder.name}: {status}  (used {r.used})")
        for label, issues in (("initial", r.issues_initial), ("after retry", r.issues_final if r.retried else [])):
            for i in issues:
                print(f"   [{label}] {i.severity.upper():7s} {i.code}: {i.message}")
        save_json(r, folder / "04_validate.json")


if __name__ == "__main__":
    main()
