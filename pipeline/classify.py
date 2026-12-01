from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .common import get_device, load_config, load_image, save_json, timer

DOCUMENT_LABELS = ("receipt", "invoice")


def _features(out) -> torch.Tensor:
    # transformers 5.x returns an output object instead of a tensor
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    scores: dict[str, float]
    is_document: bool
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


class Classifier:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        ccfg = self.cfg["classify"]
        self.device = get_device(self.cfg)
        self.min_conf = ccfg.get("min_confidence", 0.5)
        self.model = CLIPModel.from_pretrained(ccfg["model"]).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(ccfg["model"])
        self.labels = list(ccfg["labels"])
        self.text_emb, self.owner = self._encode_prompts(ccfg["labels"])

    @torch.no_grad()
    def _encode_prompts(self, labels: dict[str, list[str]]) -> tuple[torch.Tensor, torch.Tensor]:
        # every prompt is scored separately, a class gets the sum of its prompts' probabilities
        prompts, owner = [], []
        for k, ps in enumerate(labels.values()):
            prompts += ps
            owner += [k] * len(ps)
        tok = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        emb = _features(self.model.get_text_features(**tok))
        return emb / emb.norm(dim=-1, keepdim=True), torch.tensor(owner, device=self.device)

    @torch.no_grad()
    def classify(self, image: str | Path | Image.Image) -> ClassificationResult:
        timings: dict[str, float] = {}
        with timer(timings, "classify_s"):
            img = load_image(image)
            px = self.processor(images=img, return_tensors="pt").to(self.device)
            img_emb = _features(self.model.get_image_features(**px))
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            logits = self.model.logit_scale.exp() * img_emb @ self.text_emb.T
            prompt_probs = logits.softmax(dim=-1)[0]
            probs = torch.zeros(len(self.labels), device=self.device).index_add_(0, self.owner, prompt_probs)
            probs = probs.cpu().tolist()

        scores = {lab: round(p, 4) for lab, p in zip(self.labels, probs)}
        label = max(scores, key=scores.get)
        conf = scores[label]
        warnings = []
        if conf < self.min_conf:
            warnings.append(f"low classifier confidence ({conf:.2f} < {self.min_conf}) for '{label}'")
        return ClassificationResult(
            label=label,
            confidence=conf,
            scores=scores,
            is_document=label in DOCUMENT_LABELS,
            warnings=warnings,
            timings=timings,
        )

    def unload(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1: CLIP zero-shot document classifier")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    clf = Classifier()
    print(f"device={clf.device}  classes={clf.labels}")
    for p in args.images:
        r = clf.classify(p)
        scores = "  ".join(f"{k}={v:.2f}" for k, v in r.scores.items())
        stop = "" if r.is_document else "  -> STOP (not a document)"
        print(f"{p.name:40s} {r.label:8s} {r.confidence:.2f}   [{scores}]{stop}")
        for w in r.warnings:
            print(f"    ! {w}")
        if args.out:
            save_json(r, args.out / p.stem / "01_classify.json")


if __name__ == "__main__":
    main()
