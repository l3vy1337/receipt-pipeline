from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .common import get_device, load_config, load_image, save_json, timer


@dataclass
class OCRWord:
    text: str
    box: list[int]  # x1, y1, x2, y2 in the preprocessed image
    confidence: float


@dataclass
class OCRLine:
    text: str
    box: list[int]
    confidence: float
    min_confidence: float
    words: list[OCRWord]


@dataclass
class OCRResult:
    lines: list[OCRLine]
    text: str
    mean_confidence: float
    low_confidence_words: list[str]
    deskew_angle: float
    scale: float
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


def resize_max_side(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = gray.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return gray, scale


def estimate_skew(gray: np.ndarray, max_angle: float = 15.0, min_gain: float = 1.5) -> float:
    # projection profile: text rows are sharpest when the image is straight.
    # adaptive threshold so dark backgrounds around the paper don't count as ink
    small, _ = resize_max_side(gray, 800)
    binary = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h, w = binary.shape
    center = (w / 2, h / 2)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST)
        rows = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(np.diff(rows)))

    best = 0.0
    for step, span in ((1.0, max_angle), (0.1, 1.0)):
        angles = np.arange(best - span, best + span + step / 2, step)
        best = float(max(angles, key=score))
    if score(best) < min_gain * score(0.0):
        return 0.0
    return round(best, 2)


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    border = int(np.median(gray))
    return cv2.warpAffine(gray, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=border)


def preprocess(img: Image.Image, max_side: int = 1600, clahe: bool = True, deskew: bool = True) -> tuple[np.ndarray, float, float]:
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    gray, scale = resize_max_side(gray, max_side)
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    angle = 0.0
    if deskew:
        angle = estimate_skew(gray)
        if abs(angle) >= 0.3:
            gray = rotate(gray, angle)
    return gray, scale, angle


def group_lines(words: list[OCRWord]) -> list[OCRLine]:
    if not words:
        return []
    heights = [w.box[3] - w.box[1] for w in words]
    tol = 0.5 * float(np.median(heights))
    rows: list[list[OCRWord]] = []
    for w in sorted(words, key=lambda w: (w.box[1] + w.box[3]) / 2):
        cy = (w.box[1] + w.box[3]) / 2
        if rows:
            last = rows[-1]
            last_cy = np.mean([(x.box[1] + x.box[3]) / 2 for x in last])
            if abs(cy - last_cy) <= tol:
                last.append(w)
                continue
        rows.append([w])

    lines = []
    for row in rows:
        row.sort(key=lambda w: w.box[0])
        confs = [w.confidence for w in row]
        # mark column gaps so "5 | 2 490 Ft | 12 450 Ft" stays unambiguous for the LLM
        text = row[0].text
        for prev, w in zip(row, row[1:]):
            gap = w.box[0] - prev.box[2]
            text += (" | " if gap > 2 * tol else " ") + w.text
        lines.append(OCRLine(
            text=text,
            box=[min(w.box[0] for w in row), min(w.box[1] for w in row),
                 max(w.box[2] for w in row), max(w.box[3] for w in row)],
            confidence=round(float(np.mean(confs)), 4),
            min_confidence=round(min(confs), 4),
            words=row,
        ))
    return lines


class OCR:
    def __init__(self, cfg: dict | None = None):
        import easyocr

        self.cfg = cfg or load_config()
        self.ocfg = self.cfg["ocr"]
        self.device = get_device(self.cfg)
        self.reader = easyocr.Reader(self.ocfg["languages"], gpu=self.device == "cuda", verbose=False)

    def run(self, image: str | Path | Image.Image, clahe: bool | None = None, deskew: bool | None = None) -> tuple[OCRResult, np.ndarray]:
        o = self.ocfg
        timings: dict[str, float] = {}
        with timer(timings, "preprocess_s"):
            gray, scale, angle = preprocess(
                load_image(image),
                max_side=o["max_side"],
                clahe=o["clahe"] if clahe is None else clahe,
                deskew=o["deskew"] if deskew is None else deskew,
            )
        with timer(timings, "ocr_s"):
            raw = self.reader.readtext(gray, detail=1, paragraph=False)

        words = []
        for poly, text, conf in raw:
            xs = [int(p[0]) for p in poly]
            ys = [int(p[1]) for p in poly]
            words.append(OCRWord(text=text, box=[min(xs), min(ys), max(xs), max(ys)], confidence=round(float(conf), 4)))
        lines = group_lines(words)

        thr = o["low_conf_threshold"]
        low = [w.text for w in words if w.confidence < thr]
        mean_conf = round(float(np.mean([w.confidence for w in words])), 4) if words else 0.0
        warnings = []
        if not words:
            warnings.append("OCR found no text")
        elif mean_conf < thr:
            warnings.append(f"low mean OCR confidence ({mean_conf:.2f})")
        if low:
            warnings.append(f"{len(low)}/{len(words)} words below confidence {thr}")

        result = OCRResult(
            lines=lines,
            text="\n".join(l.text for l in lines),
            mean_confidence=mean_conf,
            low_confidence_words=low,
            deskew_angle=angle,
            scale=round(scale, 4),
            warnings=warnings,
            timings=timings,
        )
        return result, gray

    def unload(self) -> None:
        del self.reader
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def draw_overlay(gray: np.ndarray, result: OCRResult, thr: float) -> np.ndarray:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for line in result.lines:
        for w in line.words:
            color = (0, 170, 0) if w.confidence >= thr else (0, 0, 230)
            x1, y1, x2, y2 = w.box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    return img


def save_outputs(out_dir: Path, result: OCRResult, gray: np.ndarray, thr: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(result, out_dir / "02_ocr.json")
    (out_dir / "02_ocr.txt").write_text(result.text, encoding="utf-8")
    cv2.imwrite(str(out_dir / "02_preprocessed.png"), gray)
    cv2.imwrite(str(out_dir / "02_overlay.png"), draw_overlay(gray, result, thr))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: preprocessing + EasyOCR")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--show-text", action="store_true")
    args = ap.parse_args()

    ocr = OCR()
    thr = ocr.ocfg["low_conf_threshold"]
    for p in args.images:
        r, gray = ocr.run(p, clahe=False if args.no_clahe else None, deskew=False if args.no_deskew else None)
        print(f"{p.name:32s} lines={len(r.lines):3d}  conf={r.mean_confidence:.2f}  "
              f"skew={r.deskew_angle:+.1f}  t={r.timings['ocr_s']:.2f}s")
        for w in r.warnings:
            print(f"    ! {w}")
        if args.show_text:
            print("    " + r.text.replace("\n", "\n    "))
        if args.out:
            save_outputs(args.out / p.stem, r, gray, thr)


if __name__ == "__main__":
    main()
