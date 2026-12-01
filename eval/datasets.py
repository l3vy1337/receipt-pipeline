from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterator

from dateutil import parser as dateparser
from PIL import Image

from pipeline.common import ROOT, load_image
from pipeline.extract import parse_number
from pipeline.ocr import OCRWord, group_lines

DATA = ROOT / "data"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
FIELDS = ("vendor", "date", "items", "total", "vat")


@dataclass
class Sample:
    id: str
    source: str
    doc_type: str            # receipt | invoice | other
    image: Image.Image
    gt: dict | None = None   # only the labelled fields are present
    gt_text: str | None = None


def boxes_to_text(words: list[tuple[str, list[int]]]) -> str:
    ws = [OCRWord(t, [int(v) for v in b], 1.0) for t, b in words if t.strip()]
    return "\n".join(l.text.replace(" | ", " ") for l in group_lines(ws))


def _as_list(x) -> list:
    return x if isinstance(x, list) else [x] if x else []


def cord_fields(gt_parse: dict) -> dict:
    def item(m: dict) -> dict:
        qty = parse_number(str(m.get("cnt", "")).lower().replace("x", "")) if m.get("cnt") else None
        return {"name": m["nm"], "qty": qty, "price": parse_number(m.get("price"))}

    items = []
    for m in _as_list(gt_parse.get("menu")):
        if not isinstance(m, dict) or "nm" not in m:
            continue
        items.append(item(m))
        # add-ons with their own price ("sub") are separate lines on the receipt
        for s in _as_list(m.get("sub")):
            if isinstance(s, dict) and "nm" in s and parse_number(s.get("price")):
                items.append(item(s))
    total = next((t for t in _as_list(gt_parse.get("total")) if isinstance(t, dict)), {})
    sub = next((s for s in _as_list(gt_parse.get("sub_total")) if isinstance(s, dict)), {})
    return {
        "items": items,
        "total": parse_number(total.get("total_price")),
        "vat": parse_number(sub.get("tax_price")),
    }


def load_cord(split: str = "test", limit: int | None = None) -> Iterator[Sample]:
    from datasets import load_dataset

    ds = load_dataset("naver-clova-ix/cord-v2", split=split, streaming=True)
    for i, row in enumerate(islice(ds, limit)):
        gt = json.loads(row["ground_truth"])
        words = [(w["text"], [w["quad"]["x1"], w["quad"]["y1"], w["quad"]["x3"], w["quad"]["y3"]])
                 for line in gt["valid_line"] for w in line["words"]]
        fields = cord_fields(gt["gt_parse"])
        if fields["total"] is None:
            continue
        yield Sample(f"cord_{split}_{i:03d}", "cord", "receipt", row["image"].convert("RGB"), fields, boxes_to_text(words))


def sroie_date(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        return dateparser.parse(raw, dayfirst=True).date().isoformat()
    except (ValueError, OverflowError):
        return None


def load_sroie(split: str = "test", limit: int | None = None) -> Iterator[Sample]:
    from datasets import load_dataset

    ds = load_dataset("jsdnrs/ICDAR2019-SROIE", split=split, streaming=True)
    for row in islice(ds, limit):
        e = row["entities"]
        gt = {"vendor": e.get("company") or None, "date": sroie_date(e.get("date")), "total": parse_number(e.get("total"))}
        yield Sample(f"sroie_{row['key']}", "sroie", "receipt", row["image"].convert("RGB"), gt,
                     boxes_to_text(list(zip(row["words"], row["bboxes"]))))


RVL_INVOICE = "invoice"


def load_rvl(per_class: int = 50, split: str = "test") -> Iterator[Sample]:
    """Invoices and hard negatives (letters, forms, memos, ...) from RVL-CDIP."""
    from datasets import load_dataset

    ds = load_dataset("jordyvl/rvl_cdip_100_examples_per_class", split=split, streaming=True)
    names = ds.features["label"].names
    n_other_classes = len(names) - 1
    other_per_class = max(1, round(per_class / n_other_classes))
    seen: dict[str, int] = {}
    for i, row in enumerate(ds):
        cls = names[row["label"]]
        limit = per_class if cls == RVL_INVOICE else other_per_class
        if seen.get(cls, 0) >= limit:
            continue
        seen[cls] = seen.get(cls, 0) + 1
        doc_type = "invoice" if cls == RVL_INVOICE else "other"
        yield Sample(f"rvl_{cls.replace(' ', '_')}_{i:04d}", f"rvl:{cls}", doc_type, row["image"].convert("RGB"))


def _label_file(img: Path) -> Path | None:
    for cand in (img.with_suffix(".json"), img.with_suffix(".gt.json")):
        if cand.exists():
            return cand
    return None


def load_folder(folder: Path, source: str, default_type: str, limit: int | None = None,
                pattern: str = "*") -> Iterator[Sample]:
    """Images with an optional <stem>.json / <stem>.gt.json label file next to them.
    Label keys: doc_type, vendor, date (YYYY-MM-DD), items [{name, qty, price}], total, vat, text."""
    images = sorted(p for p in folder.glob(pattern) if p.suffix.lower() in IMAGE_EXT)
    for img in islice(images, limit):
        label = json.loads(lf.read_text(encoding="utf-8")) if (lf := _label_file(img)) else {}
        gt = {k: label[k] for k in FIELDS if k in label} or None
        sid = img.stem if img.stem.startswith(source) else f"{source}_{img.stem}"
        yield Sample(sid, source, label.get("doc_type", default_type), load_image(img), gt,
                     label.get("text"))


def load_own(limit: int | None = None) -> Iterator[Sample]:
    yield from load_folder(DATA / "own_receipts", "own", "receipt", limit)


def load_synthetic(limit: int | None = None) -> Iterator[Sample]:
    yield from load_folder(DATA / "samples", "synthetic", "receipt", limit, pattern="synthetic_*")


def load_invoices(limit: int | None = None) -> Iterator[Sample]:
    yield from load_folder(DATA / "invoices", "invoices", "invoice", limit)


def load_negatives(limit: int | None = None) -> Iterator[Sample]:
    yield from load_folder(DATA / "negatives", "negatives", "other", limit)


EXTRACTION_SETS = {"cord": load_cord, "sroie": load_sroie, "own": load_own, "synthetic": load_synthetic,
                   "invoices": load_invoices}


def classification_set(per_class: int = 50, dev: bool = False) -> Iterator[Sample]:
    # dev = splits used for prompt tuning, never for the reported numbers
    cord_split, sroie_split, rvl_split = ("validation", "train", "validation") if dev else ("test", "test", "test")
    yield from load_cord(cord_split, limit=per_class // 2)
    yield from load_sroie(sroie_split, limit=per_class - per_class // 2)
    if not dev:
        yield from load_own()
        yield from load_synthetic()
        yield from load_invoices()
        yield from load_negatives()
        yield from load_folder(DATA / "samples", "photo", "other", pattern="other_*")
    yield from load_rvl(per_class, rvl_split)
