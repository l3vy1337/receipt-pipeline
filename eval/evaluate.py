from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from pipeline.common import ROOT, load_config
from pipeline.run import Pipeline
from pipeline.validate import errors, validate_and_correct

from .datasets import EXTRACTION_SETS, classification_set, load_cord, load_sroie
from .metrics import cer, cer_bag, field_scores

LABELS = ["receipt", "invoice", "other"]
FIELD_ORDER = ["vendor", "vendor_fuzzy", "date", "total", "vat", "items", "items_f1", "key_fields_correct"]


def pct(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{100 * x:.1f}%"


def md(df: pd.DataFrame, index: bool = False) -> str:
    return df.to_markdown(index=index) if len(df) else "_no data_"


# ---------------------------------------------------------------- classifier

def eval_classifier(pipe: Pipeline, per_class: int, out: Path) -> str:
    rows = []
    for s in classification_set(per_class):
        r = pipe.classifier.classify(s.image)
        rows.append({"id": s.id, "source": s.source, "true": s.doc_type, "pred": r.label, "confidence": r.confidence})
        print(f"  cls {s.id:40s} {s.doc_type:8s} -> {r.label:8s} {r.confidence:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "classifier.csv", index=False)

    cm = confusion_matrix(df["true"], df["pred"], labels=LABELS)
    cm_df = pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])
    cm_df.to_csv(out / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("CLIP zero-shot classifier")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    rep = classification_report(df["true"], df["pred"], labels=LABELS, output_dict=True, zero_division=0)
    per_class = pd.DataFrame([{"class": l, "n": int(rep[l]["support"]), "precision": pct(rep[l]["precision"]),
                               "recall": pct(rep[l]["recall"]), "f1": pct(rep[l]["f1-score"])} for l in LABELS])
    is_doc = lambda x: x != "other"
    gate_acc = (df["true"].map(is_doc) == df["pred"].map(is_doc)).mean()
    by_source = (df.assign(correct=df["true"] == df["pred"]).groupby("source")
                 .agg(n=("correct", "size"), accuracy=("correct", "mean")).reset_index())
    by_source["accuracy"] = by_source["accuracy"].map(pct)

    return "\n\n".join([
        "## 1. Classifier (CLIP zero-shot)",
        f"n = {len(df)} · accuracy **{pct(accuracy_score(df['true'], df['pred']))}** · "
        f"document-vs-other accuracy (the pipeline's stop decision) **{pct(gate_acc)}**",
        "### Confusion matrix\n\n" + md(cm_df, index=True) + "\n\n![confusion matrix](confusion_matrix.png)",
        "### Per class\n\n" + md(per_class),
        "### Accuracy per source\n\n" + md(by_source),
    ])


# ---------------------------------------------------------------- OCR ablation

def eval_ocr_ablation(pipe: Pipeline, n: int) -> str:
    samples = [s for s in list(load_cord(limit=n)) + list(load_sroie(limit=n)) if s.gt_text]
    rows = []
    for clahe in (False, True):
        for deskew in (False, True):
            for s in samples:
                r, _ = pipe.ocr.run(s.image, clahe=clahe, deskew=deskew)
                rows.append({"source": s.source, "clahe": clahe, "deskew": deskew, "cer": cer(s.gt_text, r.text),
                             "confidence": r.mean_confidence})
            print(f"  ocr ablation clahe={clahe} deskew={deskew} done", flush=True)
    df = pd.DataFrame(rows)
    t = df.groupby(["clahe", "deskew", "source"]).agg(cer=("cer", "mean"), confidence=("confidence", "mean")).unstack("source")
    t.columns = [f"{m} {src}" for m, src in t.columns]
    t = t.reset_index()
    for c in t.columns:
        if c.startswith("cer"):
            t[c] = t[c].map(pct)
        elif c.startswith("confidence"):
            t[c] = t[c].map(lambda v: f"{v:.2f}")
    return f"## OCR preprocessing ablation\n\n{len(samples)} images, mean CER (lower is better)\n\n" + md(t)


# ---------------------------------------------------------------- extraction / validation / retry

def eval_sample(pipe: Pipeline, s, cfg: dict) -> dict:
    row: dict = {"id": s.id, "source": s.source, "doc_type": s.doc_type}
    t0 = time.perf_counter()
    c = pipe.classifier.classify(s.image)
    row.update(cls_label=c.label, cls_conf=c.confidence, classified_as_doc=c.is_document)
    doc_type = c.label if c.is_document else s.doc_type

    ocr, _ = pipe.ocr.run(s.image)
    row.update(ocr_conf=ocr.mean_confidence, ocr_lines=len(ocr.lines), ocr_s=ocr.timings["ocr_s"])
    if s.gt_text:
        row["cer"] = cer(s.gt_text, ocr.text)
        row["cer_bag"] = cer_bag(s.gt_text, ocr.text)

    first = pipe.extractor.extract(ocr.text, doc_type)
    rep = validate_and_correct(first, ocr, ocr.text, doc_type, cfg, pipe.extractor)
    row.update(
        extract_s=first.llm["seconds"], parse_error=first.error,
        valid_initial=rep.valid_initial, retried=rep.retried, fixed_by_retry=rep.fixed_by_retry,
        valid_final=rep.valid_final, used=rep.used,
        errors_initial=[i.code for i in errors(rep.issues_initial)],
        errors_retry=[i.code for i in errors(rep.issues_retry)],
        first=first.data, final=rep.final,
    )
    if s.gt:
        row["gt"] = s.gt
        row["score_first"] = field_scores(first.data, s.gt)
        row["score_final"] = field_scores(rep.final, s.gt)
        row["score_e2e"] = field_scores(rep.final if c.is_document else None, s.gt)
    row["total_s"] = round(time.perf_counter() - t0, 3)
    return row


def run_extraction(pipe: Pipeline, names: list[str], limit: int, jsonl: Path, resume: bool, cfg: dict) -> list[dict]:
    done = {}
    if resume and jsonl.exists():
        done = {r["id"]: r for r in map(json.loads, jsonl.read_text().splitlines())}
    elif jsonl.exists():
        jsonl.unlink()
    rows = []
    with jsonl.open("a", encoding="utf-8") as f:
        for name in names:
            for s in EXTRACTION_SETS[name](limit=limit):
                if s.id in done:
                    rows.append(done[s.id])
                    continue
                try:
                    row = eval_sample(pipe, s, cfg)
                except Exception as e:
                    traceback.print_exc()
                    row = {"id": s.id, "source": s.source, "doc_type": s.doc_type, "error": f"{type(e).__name__}: {e}"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                sf, sl = row.get("score_first") or {}, row.get("score_final") or {}
                print(f"  {s.id:40s} cer={row.get('cer', float('nan')):.2f} valid={row.get('valid_initial')} "
                      f"retried={row.get('retried')} correct first={sf.get('key_fields_correct')} "
                      f"final={sl.get('key_fields_correct')} {row.get('total_s', 0):.1f}s", flush=True)
    return rows


def field_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    recs = []
    for _, r in df[df[col].notna()].iterrows():
        for k, v in r[col].items():
            if v is not None:
                recs.append({"source": r["source"], "field": k, "value": float(v)})
    return pd.DataFrame(recs)


def summarize_extraction(rows: list[dict], out: Path) -> str:
    df = pd.DataFrame(rows)
    pd.json_normalize(rows).to_csv(out / "per_sample.csv", index=False)
    if "error" in df:
        failed = df["error"].notna().sum()
        df = df[df["error"].isna()] if failed else df
    else:
        failed = 0
    parts = []

    # OCR
    ocr = df.groupby("source").agg(n=("id", "size"), ocr_conf=("ocr_conf", "mean"))
    if "cer" in df:
        ocr = ocr.join(df.groupby("source").agg(cer=("cer", "mean"), cer_median=("cer", "median"),
                                                cer_bag=("cer_bag", "mean")))
        for c in ("cer", "cer_median", "cer_bag"):
            ocr[c] = ocr[c].map(pct)
    ocr["ocr_conf"] = ocr["ocr_conf"].map(lambda v: f"{v:.2f}")
    parts.append("## 2. OCR (EasyOCR + preprocessing)\n\n"
                 "CER = character error rate (edit distance / reference length) against the dataset's text, both "
                 "grouped into lines in reading order. `cer_bag` aligns tokens regardless of order (reading-order "
                 "differences are free, split or merged tokens cost more).\n\n" + md(ocr.reset_index()))

    # per-field exact match, first vs final
    labelled = df[df.get("score_first").notna()] if "score_first" in df else df.iloc[0:0]
    if len(labelled):
        t1 = field_table(labelled, "score_first").assign(stage="without retry")
        t2 = field_table(labelled, "score_final").assign(stage="with validation + retry")
        t3 = field_table(labelled, "score_e2e").assign(stage="end-to-end (with classifier stop)")
        long = pd.concat([t1, t2, t3])
        piv = long.pivot_table(index=["source", "field"], columns="stage", values="value", aggfunc="mean")
        n = long[long["stage"] == "without retry"].groupby(["source", "field"]).size().rename("n")
        piv = piv.join(n)[["n", "without retry", "with validation + retry", "end-to-end (with classifier stop)"]]
        piv = piv.reindex(sorted(piv.index, key=lambda x: (x[0], FIELD_ORDER.index(x[1]) if x[1] in FIELD_ORDER else 99)))
        for c in piv.columns[1:]:
            piv[c] = piv[c].map(pct)
        parts.append("## 3. Extraction – per-field exact match\n\n"
                     "Normalized exact match (vendor: case/accents/punctuation ignored; amounts ±0.01; items: the "
                     "multiset of line prices). `vendor_fuzzy` and `items_f1` are partial-credit scores. "
                     "`key_fields_correct` = every labelled field among date, items, total, vat is correct.\n\n"
                     + md(piv.reset_index()))

        # validation catch rate / false alarms
        v = labelled.assign(
            wrong=labelled["score_first"].map(lambda s: s.get("key_fields_correct") is False),
            correct=labelled["score_first"].map(lambda s: s.get("key_fields_correct") is True),
            flagged=~labelled["valid_initial"].astype(bool),
        )
        v = v[v["wrong"] | v["correct"]]

        def vstats(g):
            w, c, fl = g["wrong"], g["correct"], g["flagged"]
            return pd.Series({
                "n": len(g), "first answer wrong": int(w.sum()),
                "catch rate (flagged | wrong)": pct((fl & w).sum() / w.sum()) if w.sum() else "–",
                "false alarms (flagged | correct)": pct((fl & c).sum() / c.sum()) if c.sum() else "–",
                "flag precision (wrong | flagged)": pct((fl & w).sum() / fl.sum()) if fl.sum() else "–",
            })

        vt = pd.concat([v.groupby("source").apply(vstats, include_groups=False),
                        vstats(v).to_frame("all").T])
        parts.append("## 4. Validation\n\nA first answer is *wrong* if any labelled key field (date, items, total, vat) "
                     "differs from the ground truth. *Flagged* = validation found at least one error. "
                     "SROIE labels only date and total, so a correct flag about wrong items counts as a false alarm "
                     "there; CORD (items, total, vat) is the fairer measure.\n\n"
                     + md(vt.reset_index(names="source")))

        # retry
        r = labelled[labelled["retried"].astype(bool)]
        if len(r):
            fw = r["score_first"].map(lambda s: s.get("key_fields_correct") is False)
            fc = r["score_final"].map(lambda s: s.get("key_fields_correct") is True)
            first_ok = r["score_first"].map(lambda s: s.get("key_fields_correct") is True)
            final_bad = r["score_final"].map(lambda s: s.get("key_fields_correct") is False)
            rt = pd.DataFrame([{
                "retried": len(r),
                "validator satisfied after retry": f"{int(r['fixed_by_retry'].astype(bool).sum())} ({pct(r['fixed_by_retry'].astype(bool).mean())})",
                "retry answer used": int((r["used"] == "retry").sum()),
                "wrong → correct (ground truth)": f"{int((fw & fc).sum())} / {int(fw.sum())}",
                "correct → wrong (harm)": int((first_ok & final_bad).sum()),
            }])
            parts.append("## 5. Self-correction retry\n\n" + md(rt))

        e2e = long[long["field"] == "key_fields_correct"].groupby("stage")["value"].agg(["size", "mean"])
        e2e = e2e.reindex(["without retry", "with validation + retry", "end-to-end (with classifier stop)"])
        e2e = e2e.rename(columns={"size": "n", "mean": "documents fully correct"})
        e2e["documents fully correct"] = e2e["documents fully correct"].map(pct)
        parts.append("## 6. End-to-end\n\n" + md(e2e.reset_index()))

    codes = pd.Series([c for cs in df["errors_initial"] for c in cs]).value_counts()
    parts.append("## Validation errors raised (first answers)\n\n"
                 + md(codes.rename_axis("check").reset_index(name="count")))
    timing = df[["ocr_s", "extract_s", "total_s"]].mean().map(lambda v: f"{v:.2f} s").to_frame("mean").T
    parts.append("## Timing per document\n\n" + md(timing))
    if failed:
        parts.append(f"_{failed} samples failed with an exception, see per_sample.csv._")
    return "\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate every stage of the pipeline")
    ap.add_argument("--datasets", nargs="+", default=["cord", "sroie", "synthetic", "own", "invoices"],
                    choices=list(EXTRACTION_SETS))
    ap.add_argument("--limit", type=int, default=50, help="documents per dataset for extraction")
    ap.add_argument("--cls-per-class", type=int, default=50)
    ap.add_argument("--ocr-ablation", type=int, default=0, metavar="N", help="also compare preprocessing on N images per dataset")
    ap.add_argument("--skip-classifier", action="store_true")
    ap.add_argument("--skip-extraction", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse per_sample.jsonl from an interrupted run")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    cfg = load_config()
    args.out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(cfg)
    ex = cfg["extract"]
    sections = [
        "# Evaluation results",
        f"{dt.datetime.now():%Y-%m-%d %H:%M} · classifier `{cfg['classify']['model']}` · OCR EasyOCR "
        f"{'+'.join(cfg['ocr']['languages'])} · LLM `{ex[ex['backend']]['model']}` ({ex['backend']})",
    ]
    if not args.skip_classifier:
        print("classifier…")
        sections.append(eval_classifier(pipe, args.cls_per_class, args.out))
    if not args.skip_extraction:
        print("extraction…")
        rows = run_extraction(pipe, args.datasets, args.limit, args.out / "per_sample.jsonl", args.resume, cfg)
        if rows:
            sections.append(summarize_extraction(rows, args.out))
    if args.ocr_ablation:
        print("ocr ablation…")
        sections.append(eval_ocr_ablation(pipe, args.ocr_ablation))

    report = "\n\n".join(sections) + "\n"
    (args.out / "results.md").write_text(report, encoding="utf-8")
    print(f"\nwrote {args.out / 'results.md'}")


if __name__ == "__main__":
    main()
