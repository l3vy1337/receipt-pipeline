from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

AMOUNT_TOL = 0.01
KEY_FIELDS = ("date", "items", "total", "vat")  # the fields validation can check


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_text(s: str) -> str:
    s = s.replace(" | ", " ").lower()
    return " ".join(s.split())


def bag_distance(ref_tokens: list[str], hyp_tokens: list[str]) -> int:
    # greedy token alignment: each reference token is matched to its most similar unused OCR token,
    # unmatched tokens count as full deletions / insertions
    hyp = list(hyp_tokens)
    dist = 0
    for r in sorted(ref_tokens, key=len, reverse=True):
        best, best_d = None, len(r)
        for k, h in enumerate(hyp):
            d = Levenshtein.distance(r, h)
            if d < best_d:
                best, best_d = k, d
        dist += best_d
        if best is not None:
            del hyp[best]
    return dist + sum(len(h) for h in hyp)


def cer(ref: str, hyp: str) -> float:
    r, h = norm_text(ref), norm_text(hyp)
    return Levenshtein.distance(r, h) / max(1, len(r))


def cer_bag(ref: str, hyp: str) -> float:
    # order-free: reading order / line grouping differences are not counted, but split or merged tokens cost more
    rt = norm_text(ref).split()
    return bag_distance(rt, norm_text(hyp).split()) / max(1, sum(map(len, rt)))


def norm_vendor(s: str | None) -> str:
    if not s:
        return ""
    s = strip_accents(s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def amount_eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= AMOUNT_TOL


def item_prices(items) -> list[float]:
    return sorted(float(i["price"]) for i in items or [] if i.get("price"))


def item_scores(pred_items, gt_items) -> dict:
    pred, gt = item_prices(pred_items), item_prices(gt_items)
    remaining, tp = list(gt), 0
    for p in pred:
        for k, g in enumerate(remaining):
            if amount_eq(p, g):
                tp += 1
                del remaining[k]
                break
    precision = tp / len(pred) if pred else float(not gt)
    recall = tp / len(gt) if gt else float(not pred)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "exact": tp == len(gt) == len(pred)}


def field_scores(pred: dict | None, gt: dict) -> dict:
    """Per-field exact match (normalized) for the fields that are labelled in gt."""
    pred = pred or {}
    out: dict = {}
    if "vendor" in gt:
        out["vendor"] = norm_vendor(pred.get("vendor")) == norm_vendor(gt["vendor"])
        out["vendor_fuzzy"] = fuzz.ratio(norm_vendor(pred.get("vendor")), norm_vendor(gt["vendor"])) / 100
    if "date" in gt:
        out["date"] = (pred.get("date") or None) == (gt["date"] or None)
    for k in ("total", "vat"):
        if k in gt:
            out[k] = amount_eq(pred.get(k), gt[k])
    if "items" in gt:
        s = item_scores(pred.get("items"), gt["items"])
        out["items"] = s["exact"]
        out["items_f1"] = s["f1"]
    keys = [k for k in KEY_FIELDS if k in out]
    out["key_fields_correct"] = all(out[k] for k in keys) if keys else None
    return out
