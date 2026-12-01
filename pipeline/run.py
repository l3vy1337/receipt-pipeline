from __future__ import annotations

import argparse
import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .classify import ClassificationResult, Classifier
from .common import load_config, load_image, save_json
from .extract import ExtractionResult, Extractor
from .ocr import OCR, OCRResult, save_outputs
from .validate import ValidationReport, validate_and_correct


@dataclass
class PipelineResult:
    image: str
    status: str  # ok | warnings | invalid | not_a_document | error
    doc_type: str | None = None
    final: dict | None = None
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    classification: ClassificationResult | None = None
    ocr: OCRResult | None = None
    extraction: ExtractionResult | None = None
    validation: ValidationReport | None = None
    preprocessed: np.ndarray | None = field(default=None, repr=False)


class Pipeline:
    def __init__(self, cfg: dict | None = None, retry: bool = True):
        self.cfg = cfg or load_config()
        self.retry = retry
        self._classifier = self._ocr = self._extractor = None

    @property
    def classifier(self) -> Classifier:
        if self._classifier is None:
            self._classifier = Classifier(self.cfg)
        return self._classifier

    @property
    def ocr(self) -> OCR:
        if self._ocr is None:
            self._ocr = OCR(self.cfg)
        return self._ocr

    @property
    def extractor(self) -> Extractor:
        if self._extractor is None:
            self._extractor = Extractor(self.cfg)
        return self._extractor

    def process(self, image: str | Path | Image.Image, out_dir: Path | None = None, name: str | None = None,
                clahe: bool | None = None, deskew: bool | None = None) -> PipelineResult:
        img = load_image(image)
        name = name or (Path(image).name if not isinstance(image, Image.Image) else "upload")
        res = PipelineResult(image=name, status="ok")
        t0 = time.perf_counter()

        res.classification = self.classifier.classify(img)
        res.timings["classify_s"] = res.classification.timings["classify_s"]
        res.doc_type = res.classification.label
        res.warnings += res.classification.warnings
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(image, (str, Path)):
                shutil.copy(image, out_dir / f"00_input{Path(image).suffix.lower()}")
            else:
                img.save(out_dir / "00_input.png")
            save_json(res.classification, out_dir / "01_classify.json")
        if not res.classification.is_document:
            res.status = "not_a_document"
            return self._finish(res, out_dir, t0)

        res.ocr, gray = self.ocr.run(img, clahe=clahe, deskew=deskew)
        res.preprocessed = gray
        res.timings.update(res.ocr.timings)
        res.warnings += res.ocr.warnings
        if out_dir:
            save_outputs(out_dir, res.ocr, gray, self.cfg["ocr"]["low_conf_threshold"])

        res.extraction = self.extractor.extract(res.ocr.text, res.doc_type)
        res.timings["extract_s"] = res.extraction.llm["seconds"]
        if out_dir:
            save_json(res.extraction, out_dir / "03_extract.json")

        t = time.perf_counter()
        res.validation = validate_and_correct(res.extraction, res.ocr, res.ocr.text, res.doc_type, self.cfg,
                                              self.extractor if self.retry else None, retry=self.retry)
        res.timings["validate_s"] = round(time.perf_counter() - t, 3)
        if out_dir:
            save_json(res.validation, out_dir / "04_validate.json")

        v = res.validation
        res.final = v.final
        res.warnings += [f"{i.field}: {i.message}" for i in v.issues_final]
        if not v.valid_final:
            res.status = "invalid"
        elif res.warnings:
            res.status = "warnings"
        return self._finish(res, out_dir, t0)

    def _finish(self, res: PipelineResult, out_dir: Path | None, t0: float) -> PipelineResult:
        res.timings["total_s"] = round(time.perf_counter() - t0, 3)
        if out_dir:
            summary = {k: getattr(res, k) for k in ("image", "status", "doc_type", "final", "warnings", "timings", "error")}
            if res.validation:
                summary["retried"] = res.validation.retried
                summary["fixed_by_retry"] = res.validation.fixed_by_retry
            save_json(summary, out_dir / "05_result.json")
        return res


def print_result(r: PipelineResult) -> None:
    head = f"{r.image}: {r.status.upper()}"
    if r.classification:
        head += f"  [{r.doc_type} {r.classification.confidence:.2f}]"
    if r.validation and r.validation.retried:
        head += "  (retry fixed it)" if r.validation.fixed_by_retry else "  (retry did not fix it)"
    print(f"\n== {head}  {r.timings.get('total_s', 0):.1f}s")
    if r.error:
        print(f"   error: {r.error}")
    if r.final:
        f = r.final
        print(f"   vendor={f['vendor']!r} date={f['date']} total={f['total']} vat={f['vat']}")
        for it in f["items"]:
            print(f"     - {it['name']}  qty={it['qty']}  price={it['price']}")
    for w in r.warnings:
        print(f"   ! {w}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the whole pipeline: classify -> OCR -> extract -> validate")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: output_dir from config)")
    ap.add_argument("--no-retry", action="store_true")
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--no-deskew", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    out_root = args.out or Path(cfg["output_dir"])
    pipe = Pipeline(cfg, retry=not args.no_retry)
    counts: dict[str, int] = {}
    for p in args.images:
        try:
            r = pipe.process(p, out_root / p.stem,
                             clahe=False if args.no_clahe else None, deskew=False if args.no_deskew else None)
        except Exception as e:
            r = PipelineResult(image=p.name, status="error", error=f"{type(e).__name__}: {e}")
            traceback.print_exc()
        print_result(r)
        counts[r.status] = counts.get(r.status, 0) + 1
    print(f"\n{len(args.images)} images: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    print(f"outputs in {out_root}/")


if __name__ == "__main__":
    main()
