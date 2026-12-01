from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "samples"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def fetch_cord(n: int) -> None:
    from datasets import load_dataset

    ds = load_dataset("naver-clova-ix/cord-v2", split="test", streaming=True)
    for i, row in enumerate(ds.take(n)):
        stem = f"cord_test_{i:03d}"
        row["image"].convert("RGB").save(OUT / f"{stem}.jpg", quality=92)
        gt = json.loads(row["ground_truth"])
        (OUT / f"{stem}.gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", stem)


INVOICE_ITEMS = [("Irodai papír A4 (500 lap)", 5, 2490), ("Golyóstoll kék", 20, 190), ("Tűzőgép", 1, 3990)]
RECEIPT_ITEMS = [("TEJ 2,8% 1L", 2, 389), ("KENYÉR FEHÉR", 1, 699), ("ALMA KG", 1, 549), ("ÁSVÁNYVÍZ 1,5L", 3, 159)]


def make_invoice() -> None:
    W, H = 1240, 1754
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f, fb, fbig = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT_BOLD, 26), ImageFont.truetype(FONT_BOLD, 54)
    d.text((80, 80), "SZÁMLA", font=fbig, fill="black")
    d.text((80, 160), "Számlaszám: 2026/00123", font=f, fill="black")
    d.text((80, 200), "Kelt: 2026.11.24   Teljesítés: 2026.11.24", font=f, fill="black")
    d.text((80, 280), "Eladó:", font=fb, fill="black")
    for k, line in enumerate(["Papírgyár Kft.", "1117 Budapest, Fehérvári út 12.", "Adószám: 12345678-2-43"]):
        d.text((80, 320 + 36 * k, ), line, font=f, fill="black")
    d.text((680, 280), "Vevő:", font=fb, fill="black")
    for k, line in enumerate(["Minta Bt.", "6720 Szeged, Kárász u. 5.", "Adószám: 87654321-1-06"]):
        d.text((680, 320 + 36 * k), line, font=f, fill="black")

    y = 520
    cols = [80, 620, 760, 940]
    for x, h in zip(cols, ["Megnevezés", "Menny.", "Egységár", "Nettó"]):
        d.text((x, y), h, font=fb, fill="black")
    d.line((80, y + 40, W - 80, y + 40), fill="black", width=2)
    net = 0
    for name, qty, price in INVOICE_ITEMS:
        y += 56
        line_net = qty * price
        net += line_net
        for x, t in zip(cols, [name, str(qty), f"{price:,} Ft".replace(",", " "), f"{line_net:,} Ft".replace(",", " ")]):
            d.text((x, y), t, font=f, fill="black")
    vat = round(net * 0.27)
    y += 80
    d.line((600, y - 16, W - 80, y - 16), fill="black", width=2)
    for label, val in [("Nettó összesen:", net), ("ÁFA 27%:", vat), ("Bruttó végösszeg:", net + vat)]:
        d.text((620, y), label, font=fb, fill="black")
        d.text((940, y), f"{val:,} Ft".replace(",", " "), font=fb, fill="black")
        y += 44
    d.text((80, H - 140), "Fizetési mód: átutalás   Fizetési határidő: 2026.12.08", font=f, fill="black")
    img.save(OUT / "synthetic_invoice_hu.png")

    gt = {
        "doc_type": "invoice",
        "vendor": "Papírgyár Kft.",
        "date": "2026-11-24",
        "items": [{"name": n, "qty": q, "price": q * p} for n, q, p in INVOICE_ITEMS],
        "total": net + vat,
        "vat": vat,
        "note": "item prices are NET; total is gross",
    }
    (OUT / "synthetic_invoice_hu.gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved synthetic_invoice_hu")


def make_receipt() -> None:
    W = 480
    lines: list[tuple[str, bool]] = [
        ("KISBOLT ÉLELMISZER KFT.", True), ("1052 Budapest, Váci utca 1.", False), ("Adószám: 11223344-2-41", False),
        ("", False), ("NYUGTA", True), ("", False),
    ]
    total = 0
    for name, qty, price in RECEIPT_ITEMS:
        amount = qty * price
        total += amount
        lines.append((f"{name:<18}{amount:>8} Ft", False))
        if qty > 1:
            lines.append((f"  {qty} db x {price} Ft", False))
    vat = round(total * 27 / 127)
    lines += [("-" * 28, False), (f"{'ÖSSZESEN:':<18}{total:>8} Ft", True), (f"{'ebből ÁFA 27%:':<18}{vat:>8} Ft", False),
              ("", False), ("KÉSZPÉNZ", False), ("2026.11.28 17:42", False), ("NAV ellenőrző kód: A1B2C", False)]
    fm, fb = ImageFont.truetype(FONT_MONO, 22), ImageFont.truetype(FONT_MONO.replace(".ttf", "-Bold.ttf"), 22)
    H = 60 + 34 * len(lines)
    img = Image.new("RGB", (W, H), (250, 248, 240))
    d = ImageDraw.Draw(img)
    for k, (t, bold) in enumerate(lines):
        d.text((24, 30 + 34 * k), t, font=fb if bold else fm, fill="black")
    img = img.rotate(3, expand=True, fillcolor=(120, 120, 120))
    img.save(OUT / "synthetic_receipt_hu.png")
    gt = {
        "doc_type": "receipt",
        "vendor": "KISBOLT ÉLELMISZER KFT.",
        "date": "2026-11-28",
        "items": [{"name": n, "qty": q, "price": q * p} for n, q, p in RECEIPT_ITEMS],
        "total": total,
        "vat": vat,
    }
    (OUT / "synthetic_receipt_hu.gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved synthetic_receipt_hu")


def save_other() -> None:
    from sklearn.datasets import load_sample_images

    for name, arr in zip(["other_china.jpg", "other_flower.jpg"], load_sample_images().images):
        Image.fromarray(arr).save(OUT / name)
        print("saved", name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cord", type=int, default=4, help="number of CORD test receipts")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    make_invoice()
    make_receipt()
    save_other()
    if args.cord:
        fetch_cord(args.cord)


if __name__ == "__main__":
    main()
